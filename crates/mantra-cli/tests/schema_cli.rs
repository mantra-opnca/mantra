//! `mantra schema`: the generated Draft 2020-12 contract schemas are written byte-stably, and
//! `--check` fails on any drift from them and, in the repository's own `schemas/` directory, on a
//! committed fixture or report that no longer satisfies its schema.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn scratch(label: &str) -> PathBuf {
    let dir =
        std::env::temp_dir().join(format!("mantra-schema-cli-{label}-{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir
}

fn schema(args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_mantra"))
        .current_dir(root())
        .arg("schema")
        .args(args)
        .output()
        .unwrap()
}

fn files_of(dir: &Path) -> Vec<String> {
    let mut names: Vec<String> = fs::read_dir(dir)
        .unwrap()
        .map(|entry| entry.unwrap().file_name().to_string_lossy().to_string())
        .filter(|name| name.ends_with(".schema.json"))
        .collect();
    names.sort();
    names
}

#[test]
fn schema_writes_exactly_the_committed_contract_schemas_byte_for_byte() {
    let dir = scratch("write");
    let nested = dir.join("not/yet/there");
    let output = schema(&["--output-dir", nested.to_str().unwrap()]);
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let written = files_of(&nested);
    assert_eq!(written, files_of(&root().join("schemas")));
    assert!(written.len() >= 30, "{} schemas", written.len());
    for name in &written {
        assert_eq!(
            fs::read(nested.join(name)).unwrap(),
            fs::read(root().join("schemas").join(name)).unwrap(),
            "{name} differs from the committed schema"
        );
    }
    // A schema is pretty JSON ending in one newline.
    let model = fs::read_to_string(nested.join("model-package.schema.json")).unwrap();
    assert!(model.ends_with("}\n"));
    let value: serde_json::Value = serde_json::from_str(&model).unwrap();
    assert_eq!(
        value["$schema"],
        "https://json-schema.org/draft/2020-12/schema"
    );
    let _ = fs::remove_dir_all(dir);
}

/// A working directory holding only a copy of the committed `schemas/`, so that the default
/// directory's `--check` (which also validates the artifacts it lists, relative to the working
/// directory) finds those artifacts where the test puts them. Validating every committed artifact
/// takes seconds and is the `just schemas-check` gate's job; these tests need only the first.
fn directory_with_schemas(label: &str) -> PathBuf {
    let dir = scratch(label);
    let copy = dir.join("schemas");
    fs::create_dir_all(&copy).unwrap();
    for name in files_of(&root().join("schemas")) {
        fs::copy(root().join("schemas").join(&name), copy.join(&name)).unwrap();
    }
    dir
}

fn check_in(dir: &Path) -> Output {
    Command::new(env!("CARGO_BIN_EXE_mantra"))
        .current_dir(dir)
        .args(["schema", "--check"])
        .output()
        .unwrap()
}

#[test]
fn schema_check_in_the_default_directory_names_a_listed_artifact_that_is_missing() {
    let dir = directory_with_schemas("artifact_missing");
    let output = check_in(&dir);
    assert!(!output.status.success());
    let stderr = String::from_utf8(output.stderr).unwrap();
    // The first artifact the check lists is a model package fixture.
    // The listed path under the working directory, as the platform displays it (`.\fixtures/...`
    // on Windows).
    let listed = Path::new(".").join("fixtures/one_compartment_oral.model.json");
    assert!(
        stderr.contains(&format!("read {}", listed.display())),
        "{stderr}"
    );
    let _ = fs::remove_dir_all(dir);
}

#[test]
fn schema_check_in_the_default_directory_names_an_artifact_that_breaks_its_schema() {
    let dir = directory_with_schemas("artifact_invalid");
    fs::create_dir_all(dir.join("fixtures")).unwrap();
    // A model package with no scientific model.
    fs::write(
        dir.join("fixtures/one_compartment_oral.model.json"),
        br#"{"schema_version": "mantra.model-package/v1alpha5"}"#,
    )
    .unwrap();
    let output = check_in(&dir);
    assert!(!output.status.success());
    let stderr = String::from_utf8(output.stderr).unwrap();
    assert!(
        stderr.contains("fixtures/one_compartment_oral.model.json does not satisfy its schema"),
        "{stderr}"
    );
    let _ = fs::remove_dir_all(dir);
}

#[test]
fn schema_check_names_a_schema_that_drifted_or_is_missing() {
    let dir = scratch("drift");
    let copy = dir.join("schemas");
    fs::create_dir_all(&copy).unwrap();
    for name in files_of(&root().join("schemas")) {
        fs::copy(root().join("schemas").join(&name), copy.join(&name)).unwrap();
    }
    // An intact copy passes; the artifacts are validated only for the repository's own directory.
    let check = |dir: &Path| schema(&["--check", "--output-dir", dir.to_str().unwrap()]);
    assert!(check(&copy).status.success());

    let victim = copy.join("events.schema.json");
    let mut bytes = fs::read(&victim).unwrap();
    bytes.insert(bytes.len() - 1, b' ');
    fs::write(&victim, bytes).unwrap();
    let output = check(&copy);
    assert!(!output.status.success());
    let stderr = String::from_utf8(output.stderr).unwrap();
    assert!(
        stderr.contains("schema drift detected in") && stderr.contains("events.schema.json"),
        "{stderr}"
    );

    fs::remove_file(&victim).unwrap();
    let output = check(&copy);
    assert!(!output.status.success());
    let stderr = String::from_utf8(output.stderr).unwrap();
    assert!(
        stderr.contains("read") && stderr.contains("events.schema.json"),
        "{stderr}"
    );
    // A check never writes: the missing file is still missing.
    assert!(!victim.exists());
    let _ = fs::remove_dir_all(dir);
}
