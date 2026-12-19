//! `mantra project add-theme` (issue #87): a theme recorded from a built-in with merge patches
//! applied in order, its derivation named, and each way the request is wrong refused by name.

use serde_json::{json, Value};
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn scratch(label: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "mantra-project-theme-{label}-{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn mantra(args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_mantra"))
        .current_dir(root())
        .args(args)
        .output()
        .unwrap()
}

fn json_of(args: &[&str]) -> Value {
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

fn s(path: &Path) -> String {
    path.display().to_string()
}

#[test]
fn a_theme_from_a_built_in_takes_its_patches_in_order_and_names_its_derivation() {
    let dir = scratch("derived");
    let project = dir.join("project");
    json_of(&["project", "init", &s(&project), "--name", "themes"]);
    let first = dir.join("first.json");
    std::fs::write(&first, br#"{"interval_opacity": 0.4, "legend": "bottom"}"#).unwrap();
    let second = dir.join("second.json");
    std::fs::write(&second, br#"{"interval_opacity": 0.3}"#).unwrap();

    let record = json_of(&[
        "project",
        "add-theme",
        "--project",
        &s(&project),
        "--base",
        "print",
        "--patch",
        &s(&first),
        "--patch",
        &s(&second),
        "--note",
        "a derived theme",
        "--name",
        "house",
    ]);
    assert_eq!(record["schema_version"], "mantra.theme-record/v1alpha1");
    assert!(record["theme_id"].as_str().unwrap().starts_with("thm:"));
    // The later patch wins where both set a token; the earlier one's other tokens stay.
    assert_eq!(record["theme"]["interval_opacity"], json!(0.3));
    assert_eq!(record["theme"]["legend"], "bottom");
    assert_eq!(record["derived_from"]["base"], "print");
    assert_eq!(
        record["derived_from"]["patch_digests"]
            .as_array()
            .unwrap()
            .len(),
        2
    );
    assert_eq!(record["note"], "a derived theme");

    let error = refused(&[
        "project",
        "add-theme",
        "--project",
        &s(&project),
        "--base",
        "sepia",
    ]);
    assert!(
        error.contains("--base `sepia` is not a built-in theme (light, dark, print)"),
        "{error}"
    );

    let broken = dir.join("broken.json");
    std::fs::write(&broken, b"{ not json").unwrap();
    let error = refused(&[
        "project",
        "add-theme",
        "--project",
        &s(&project),
        "--base",
        "light",
        "--patch",
        &s(&broken),
    ]);
    assert!(error.contains("is not JSON"), "{error}");

    let invalid = dir.join("invalid.json");
    std::fs::write(&invalid, br#"{"interval_opacity": "opaque"}"#).unwrap();
    let error = refused(&[
        "project",
        "add-theme",
        "--project",
        &s(&project),
        "--base",
        "light",
        "--patch",
        &s(&invalid),
    ]);
    assert!(error.contains("the theme is invalid"), "{error}");
    let _ = std::fs::remove_dir_all(&dir);
}
