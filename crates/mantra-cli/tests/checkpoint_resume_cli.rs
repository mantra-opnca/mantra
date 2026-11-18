//! `--resume DIR` on `fit` and `fit-pipeline` (issue #304): a checkpointed run gives what a plain
//! one gives, a rerun reads what the last one left, and an optimizer that writes no checkpoints
//! refuses the flag.

use serde_json::Value;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

const MODEL: &str = "validation/basic/fixtures/simple_initial.model.json";
const EVENTS: &str = "validation/basic/fixtures/simple_population.events.json";
const RULES: &str = "crates/mantra-cli/tests/fixtures/probe_importance_em.json";

fn mantra(args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_mantra"))
        .current_dir(root())
        .args(args)
        .output()
        .unwrap()
}

/// The output with its timings removed: the one thing a resumed run may change.
fn timeless(output: &Output) -> Value {
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    fn strip(value: &mut Value) {
        match value {
            Value::Object(fields) => {
                fields.retain(|key, _| !key.ends_with("_seconds"));
                fields.values_mut().for_each(strip);
            }
            Value::Array(items) => items.iter_mut().for_each(strip),
            _ => {}
        }
    }
    let mut value: Value = serde_json::from_slice(&output.stdout).unwrap();
    strip(&mut value);
    value
}

fn scratch(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("mantra-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

/// The one file named `name` under `dir`, at any depth.
fn find(dir: &Path, name: &str) -> PathBuf {
    let mut found = Vec::new();
    let mut pending = vec![dir.to_path_buf()];
    while let Some(next) = pending.pop() {
        for entry in std::fs::read_dir(next).unwrap() {
            let path = entry.unwrap().path();
            if path.is_dir() {
                pending.push(path);
            } else if path.file_name().is_some_and(|n| n == name) {
                found.push(path);
            }
        }
    }
    assert_eq!(found.len(), 1, "{found:?}");
    found.remove(0)
}

#[test]
fn a_fit_resumed_from_its_checkpoint_gives_the_plain_fit() {
    let dir = scratch("fit-resume");
    let rules = dir.join("rules.json");
    let mut request: Value =
        serde_json::from_slice(&std::fs::read(root().join(RULES)).unwrap()).unwrap();
    request["iterations"] = 3.into();
    std::fs::write(&rules, serde_json::to_vec(&request).unwrap()).unwrap();
    let checkpoints = dir.join("checkpoints");
    let fit = |extra: &[&str]| {
        let mut args = vec![
            "fit",
            MODEL,
            EVENTS,
            "--optimizer",
            "importance-em",
            "--population-objective",
            "importance-sampling-em",
            "--importance-em-request",
            rules.to_str().unwrap(),
        ];
        args.extend_from_slice(extra);
        mantra(&args)
    };
    let plain = timeless(&fit(&[]));
    let resume = ["--resume", checkpoints.to_str().unwrap(), "--threads", "2"];
    assert_eq!(timeless(&fit(&resume)), plain);
    // The finished run's state is read back, not recomputed: a damaged one is refused by name.
    let state = find(&checkpoints, "state.json");
    assert_eq!(timeless(&fit(&resume)), plain);
    std::fs::write(&state, b"{").unwrap();
    let refused = fit(&resume);
    assert!(!refused.status.success());
    assert!(
        String::from_utf8_lossy(&refused.stderr).contains("state.json"),
        "{}",
        String::from_utf8_lossy(&refused.stderr)
    );
    // An optimizer that writes no checkpoints refuses the directory rather than ignore it.
    let refused = mantra(&[
        "fit",
        MODEL,
        EVENTS,
        "--no-uncertainty",
        "--resume",
        checkpoints.to_str().unwrap(),
    ]);
    assert!(!refused.status.success());
    assert!(
        String::from_utf8_lossy(&refused.stderr).contains("--optimizer rtr writes none"),
        "{}",
        String::from_utf8_lossy(&refused.stderr)
    );
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn a_pipeline_resumed_from_its_checkpoints_reads_its_finished_stages() {
    let dir = scratch("pipeline-resume");
    let rules: Value = serde_json::from_slice(&std::fs::read(root().join(RULES)).unwrap()).unwrap();
    let pipeline = serde_json::json!({
        "schema_version": "mantra.fit-pipeline-request/v1alpha1",
        "stages": [
            {"id": "importance-em", "optimizer": "importance-em",
             "continuation": "allow_finite_seed",
             "config": {"population_objective": {"kind": "importance_sampling_em"},
                        "importance_em": rules}},
            {"id": "evaluation", "optimizer": "importance-sampling", "from": "importance-em",
             "config": {"population_objective": {"kind": "importance_sampling_continuous"},
                        "importance_sampling": rules["final_evaluation"]}}
        ]
    });
    let request = dir.join("pipeline.json");
    std::fs::write(&request, serde_json::to_vec(&pipeline).unwrap()).unwrap();
    let checkpoints = dir.join("checkpoints");
    let run = |extra: &[&str]| {
        let mut args = vec![
            "fit-pipeline",
            MODEL,
            EVENTS,
            request.to_str().unwrap(),
            "--no-uncertainty",
        ];
        args.extend_from_slice(extra);
        mantra(&args)
    };
    let plain = timeless(&run(&[]));
    let resume = ["--resume", checkpoints.to_str().unwrap()];
    assert_eq!(timeless(&run(&resume)), plain);
    assert_eq!(timeless(&run(&resume)), plain);
    // Each stage keeps its own scope; the EM stage's own state sits in its scope beside its result.
    let state = find(&checkpoints, "state.json");
    assert!(state
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .join("stage-result.json")
        .exists());
    let mut finished = Vec::new();
    let mut pending = vec![checkpoints.clone()];
    while let Some(next) = pending.pop() {
        for entry in std::fs::read_dir(next).unwrap() {
            let path = entry.unwrap().path();
            if path.is_dir() {
                pending.push(path);
            } else if path.file_name().is_some_and(|n| n == "stage-result.json") {
                finished.push(path);
            }
        }
    }
    assert_eq!(finished.len(), 2, "{finished:?}");
    // A finished stage is read back: a damaged result is refused by name.
    std::fs::write(&finished[0], b"{").unwrap();
    let refused = run(&resume);
    assert!(!refused.status.success());
    assert!(String::from_utf8_lossy(&refused.stderr).contains("stage-result.json"));
    // A pipeline with no stage that checkpoints refuses the directory.
    let refused = mantra(&[
        "fit-pipeline",
        MODEL,
        EVENTS,
        "crates/mantra-cli/tests/fixtures/saem_then_laplace.pipeline.json",
        "--no-uncertainty",
        "--resume",
        checkpoints.to_str().unwrap(),
    ]);
    assert!(!refused.status.success());
    assert!(String::from_utf8_lossy(&refused.stderr).contains("no stage of this pipeline does"));
    let _ = std::fs::remove_dir_all(&dir);
}
