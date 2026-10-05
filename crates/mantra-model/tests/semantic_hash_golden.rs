//! Semantic-hash stability guard for every committed model fixture (issue #259, stage 0).
//!
//! Issue #259 adds optional dose-route declarations to the v1alpha5 grammar without a version
//! bump. The additive-field contract is that an omitted-when-empty field leaves the canonical JSON
//! of every existing document, and so its `semantic_hash`, untouched. This test loads every
//! `*.model.json` under `fixtures/` and `validation/` and compares the hash of the loaded package
//! with `tests/golden/semantic_hashes.json`; a document the loader rejects is recorded as
//! `unloadable` so a change in that status is also caught.
//!
//! The golden file was generated from the code before any #259 change. Regenerate only for an
//! intended change to the canonical form: `MANTRA_UPDATE_GOLDEN=1 cargo test -p mantra-model
//! --test semantic_hash_golden`.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use mantra_model::load_model_package;

fn collect(directory: &Path, out: &mut Vec<PathBuf>) {
    let Ok(entries) = std::fs::read_dir(directory) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_dir() {
            collect(&path, out);
        } else if path
            .file_name()
            .and_then(|name| name.to_str())
            .is_some_and(|name| name.ends_with(".model.json"))
        {
            out.push(path);
        }
    }
}

fn hash_of(path: &Path) -> String {
    let bytes = std::fs::read(path).unwrap();
    match load_model_package(&bytes).and_then(|loaded| loaded.package.semantic_hash()) {
        Ok(hash) => hash,
        Err(_) => "unloadable".into(),
    }
}

#[test]
fn every_committed_model_fixture_keeps_its_semantic_hash() {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
    let mut paths = Vec::new();
    for directory in ["fixtures", "validation"] {
        collect(&root.join(directory), &mut paths);
    }
    assert!(paths.len() > 100, "fixture discovery found {}", paths.len());
    let mut actual = BTreeMap::new();
    for path in paths {
        let key = path
            .strip_prefix(&root)
            .unwrap()
            .to_string_lossy()
            .replace('\\', "/");
        actual.insert(key, hash_of(&path));
    }
    let golden = root.join("crates/mantra-model/tests/golden/semantic_hashes.json");
    if std::env::var_os("MANTRA_UPDATE_GOLDEN").is_some() {
        std::fs::write(
            &golden,
            serde_json::to_string_pretty(&actual).unwrap() + "\n",
        )
        .unwrap();
        return;
    }
    let expected: BTreeMap<String, String> =
        serde_json::from_slice(&std::fs::read(&golden).expect("golden file")).unwrap();
    let mut differences = Vec::new();
    for (key, want) in &expected {
        match actual.get(key) {
            Some(got) if got == want => {}
            Some(got) => differences.push(format!("{key}: recorded {want}, now {got}")),
            None => differences.push(format!("{key}: no longer present")),
        }
    }
    for key in actual.keys().filter(|key| !expected.contains_key(*key)) {
        differences.push(format!("{key}: not in the golden file"));
    }
    assert!(differences.is_empty(), "{}", differences.join("\n"));
}
