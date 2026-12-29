//! Every committed package written as a document and read back.

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

use mantra_model::{load_model_package, ModelPackage};
use mantra_model_text::{analyze, export, format};

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

/// The packages directly in `directory`, by file name.
fn packages_in(directory: &Path, keep: impl Fn(&str) -> bool) -> Vec<PathBuf> {
    let mut out: Vec<PathBuf> = std::fs::read_dir(directory)
        .unwrap_or_else(|e| panic!("{}: {e}", directory.display()))
        .map(|entry| entry.unwrap().path())
        .filter(|path| path.file_name().and_then(|n| n.to_str()).is_some_and(&keep))
        .collect();
    out.sort();
    out
}

fn package(path: &Path) -> ModelPackage {
    let bytes = std::fs::read(path).unwrap();
    load_model_package(&bytes)
        .unwrap_or_else(|e| panic!("{}: {e}", path.display()))
        .package
}

/// What the language must hold of one package.
fn round_trip(original: &ModelPackage, compiles: bool) -> Result<(), String> {
    let text = export(original).map_err(|e| e.to_string())?;
    let once = format(&text);
    if once.text != text {
        return Err("an export is not in the formatter's layout".into());
    }
    if !once.kept.is_empty() {
        return Err("the formatter could not lay out a row of an export".into());
    }
    let analysis = analyze(&text, 1);
    let read = analysis.package.as_ref().ok_or_else(|| {
        let first = analysis
            .diagnostics
            .first()
            .map(|d| d.render("export", &text));
        format!("does not read back: {}", first.unwrap_or_default())
    })?;
    if read.canonical_digest().unwrap() != original.canonical_digest().unwrap() {
        return Err("the canonical digest moved".into());
    }
    match (&analysis.compiled, compiles) {
        (Some(compiled), true) if compiled.semantic_hash != original.semantic_hash().unwrap() => {
            return Err("the semantic hash moved".into());
        }
        (None, true) => {
            let first = analysis
                .diagnostics
                .first()
                .map(|d| d.render("export", &text));
            return Err(format!("does not compile: {}", first.unwrap_or_default()));
        }
        _ => {}
    }
    if export(read).map_err(|e| e.to_string())? != text {
        return Err("a second export differs".into());
    }
    Ok(())
}

fn hold(name: &str, paths: &[PathBuf]) {
    let mut failures = Vec::new();
    for path in paths {
        let original = package(path);
        if let Err(why) = round_trip(&original, original.compile().is_ok()) {
            failures.push(format!(
                "{}: {why}",
                path.strip_prefix(root()).unwrap().display()
            ));
        }
    }
    let passed = paths.len() - failures.len();
    println!("{name}: {passed} of {} packages", paths.len());
    assert!(
        failures.is_empty(),
        "{name}: {passed} of {} packages; failed:\n{}",
        paths.len(),
        failures.join("\n")
    );
}

#[test]
fn every_example_library_package_reads_back_as_itself() {
    let models = root().join("examples/models");
    let mut paths = Vec::new();
    let mut directories = BTreeSet::new();
    for entry in std::fs::read_dir(&models).unwrap() {
        let directory = entry.unwrap().path();
        if directory.is_dir() {
            let found = packages_in(&directory, |n| {
                n == "model.json" || n.ends_with(".model.json")
            });
            assert!(!found.is_empty(), "{} has no package", directory.display());
            directories.insert(directory.file_name().unwrap().to_str().unwrap().to_string());
            paths.extend(found);
        }
    }
    let catalog = std::fs::read_to_string(models.join("catalog.toml")).unwrap();
    for slug in &directories {
        assert!(
            catalog.contains(&format!("\"{slug}\"")),
            "{slug} is not in the catalog"
        );
    }
    paths.sort();
    assert!(paths.len() >= 52, "only {} packages found", paths.len());
    hold("example library", &paths);
}

#[test]
fn every_fixture_package_reads_back_as_itself() {
    let current = |path: &PathBuf| {
        let text = std::fs::read_to_string(path).unwrap();
        text.contains("mantra.model-package/v1alpha5")
    };
    let mut paths = Vec::new();
    for directory in ["fixtures", "validation/model_composition/fixtures"] {
        let found = packages_in(&root().join(directory), |n| n.ends_with(".model.json"));
        paths.extend(found.into_iter().filter(current));
    }
    assert!(paths.len() >= 79, "only {} packages found", paths.len());
    hold("fixtures", &paths);
}
