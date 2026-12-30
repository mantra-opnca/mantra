//! Issue #19 at the command line: a source expanded to the hand-written model, a bundle that
//! carries what its model came from, and the refusals that write nothing.

use serde_json::Value;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

const FIXTURES: &str = "validation/model_macros/fixtures";
const SOURCE: &str = "validation/model_macros/fixtures/mixed_absorption.source.json";
const EVENTS: &str = "validation/model_macros/fixtures/oral.events.json";

fn mantra(args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_mantra"))
        .current_dir(Path::new(env!("CARGO_MANIFEST_DIR")).join("../.."))
        .args(args)
        .output()
        .unwrap()
}

fn done(args: &[&str]) -> Value {
    let output = mantra(args);
    assert!(
        output.status.success(),
        "{args:?}: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    serde_json::from_slice(&output.stdout).unwrap()
}

fn refused(args: &[&str], said: &str) {
    let output = mantra(args);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(!output.status.success(), "{args:?} was not refused");
    assert!(stderr.contains(said), "expected `{said}` in: {stderr}");
}

struct Dir(PathBuf);

impl Dir {
    fn new(name: &str) -> Self {
        let path =
            std::env::temp_dir().join(format!("mantra-macro-cli-{}-{name}", std::process::id()));
        let _ = fs::remove_dir_all(&path);
        fs::create_dir_all(&path).unwrap();
        Self(path)
    }

    fn at(&self, name: &str) -> String {
        self.0.join(name).to_string_lossy().into_owned()
    }
}

impl Drop for Dir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

#[test]
fn a_source_expands_to_the_hand_written_model_and_simulates_as_it() {
    let dir = Dir::new("expand");
    let (model, report) = (dir.at("model.json"), dir.at("report.json"));
    let printed = done(&[
        "model", "expand", SOURCE, "--output", &model, "--report", &report,
    ]);
    assert_eq!(printed["schema_version"], "mantra.model-expansion/v1alpha1");
    assert_eq!(
        serde_json::from_slice::<Value>(&fs::read(&report).unwrap()).unwrap(),
        printed
    );
    // The committed report (which the schema check validates) is this one.
    let committed: Value = serde_json::from_slice(
        &fs::read(
            Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("../..")
                .join(FIXTURES)
                .join("mixed_absorption.expansion.json"),
        )
        .unwrap(),
    )
    .unwrap();
    for field in [
        "source_sha256",
        "modules",
        "expansion_sha256",
        "calls",
        "model",
    ] {
        assert_eq!(committed[field], printed[field], "{field}");
    }
    let by_hand = format!("{FIXTURES}/hand_written.model.json");
    let check = done(&["model", "check", &by_hand]);
    assert_eq!(check["semantic_hash"], printed["model"]["semantic_hash"]);
    let simulated = |model: &str| mantra(&["simulate", model, EVENTS, "--seed", "7"]).stdout;
    let expanded = simulated(&model);
    assert!(!expanded.is_empty());
    assert_eq!(expanded, simulated(&by_hand));
    // A document the catalog reads.
    done(&["document", "check", "--file", SOURCE]);
}

#[test]
fn a_bundle_carries_the_source_and_expands_it_again() {
    let dir = Dir::new("bundle");
    let (model, bundle) = (dir.at("model.json"), dir.at("run"));
    done(&["model", "expand", SOURCE, "--output", &model]);
    let run = |extra: &[&str], bundle: &str| {
        let mut args = vec![
            "simulate", &model, EVENTS, "--seed", "7", "--bundle", bundle,
        ];
        args.extend_from_slice(extra);
        done(&args)
    };
    let manifest = run(&["--model-source", SOURCE], &bundle);
    let artifacts = manifest["artifacts"].as_array().unwrap();
    let kinds: Vec<&str> = artifacts
        .iter()
        .map(|a| a["kind"].as_str().unwrap())
        .collect();
    for kind in ["model_source", "base_model", "module", "model_expansion"] {
        assert!(kinds.contains(&kind), "{kind}: {kinds:?}");
    }
    assert_eq!(done(&["verify-bundle", &bundle])["valid"], true);
    // The bundle is enough to make its model again.
    let again = dir.at("again.json");
    let source = format!("{bundle}/authoring/mixed_absorption.source.json");
    done(&["model", "expand", &source, "--output", &again]);
    assert_eq!(fs::read(&again).unwrap(), fs::read(&model).unwrap());
    // A module edited inside the bundle is found by the verifier, as any artifact is.
    fs::write(format!("{bundle}/authoring/modules/k0ka.lua"), "x = 1").unwrap();
    let output = mantra(&["verify-bundle", &bundle]);
    assert!(!output.status.success());
    // Without the flag, a bundle says nothing of a source, and the result is the same bytes.
    let plain = dir.at("plain");
    let without = run(&[], &plain);
    assert!(!without.to_string().contains("authoring/"));
    assert_eq!(without["model"], manifest["model"]);
    let results = without["artifacts"].as_array().unwrap();
    assert!(!results.is_empty());
    for result in results {
        assert!(artifacts.contains(result), "{result}");
    }
}

#[test]
fn a_source_that_is_not_the_models_or_has_nowhere_to_go_is_refused() {
    let dir = Dir::new("refused");
    let other = "fixtures/mammillary_k0ka.model.json".to_string();
    let bundle = dir.at("run");
    refused(
        &[
            "simulate",
            &other,
            EVENTS,
            "--bundle",
            &bundle,
            "--model-source",
            SOURCE,
        ],
        "it is not that source's model",
    );
    assert!(!Path::new(&bundle).exists());
    refused(
        &["simulate", &other, EVENTS, "--model-source", SOURCE],
        "this run writes none",
    );
    // A command that writes no bundle does not take the flag at all.
    refused(
        &["inspect-model", &other, "--model-source", SOURCE],
        "unexpected argument '--model-source'",
    );
}

#[test]
fn a_refused_expansion_writes_nothing_and_never_over_its_own_inputs() {
    let dir = Dir::new("writes");
    fs::create_dir_all(dir.0.join("modules")).unwrap();
    for file in [
        "base.model.json",
        "mixed_absorption.source.json",
        "modules/k0ka.lua",
        "modules/peripheral.lua",
    ] {
        fs::copy(
            Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("../..")
                .join(FIXTURES)
                .join(file),
            dir.0.join(file),
        )
        .unwrap();
    }
    let source = dir.at("mixed_absorption.source.json");
    let base = dir.at("base.model.json");
    let before = fs::read(&base).unwrap();
    refused(
        &["model", "expand", &source, "--output", &base],
        "is read by the source",
    );
    assert_eq!(fs::read(&base).unwrap(), before);
    fs::write(dir.0.join("modules/k0ka.lua"), "api_version = 1").unwrap();
    let output = dir.at("model.json");
    refused(
        &["model", "expand", &source, "--output", &output],
        "is not the file the source names",
    );
    assert!(!Path::new(&output).exists());
}
