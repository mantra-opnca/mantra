//! The repository's model fixtures, for tests that hold a rule over every one of them.

use std::path::{Path, PathBuf};

/// The repository root.
pub fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

/// A fixture's bytes, by its path from the repository root.
pub fn fixture(path: &str) -> Vec<u8> {
    std::fs::read(root().join(path)).unwrap_or_else(|e| panic!("{path}: {e}"))
}

/// Every `*.model.json` under `fixtures/` and `validation/`, sorted.
pub fn model_files() -> Vec<PathBuf> {
    fn walk(dir: &Path, out: &mut Vec<PathBuf>) {
        for entry in std::fs::read_dir(dir).unwrap() {
            let path = entry.unwrap().path();
            if path.is_dir() {
                if path
                    .file_name()
                    .is_some_and(|n| n == "target" || n == ".git")
                {
                    continue;
                }
                walk(&path, out);
            } else if path
                .file_name()
                .and_then(|n| n.to_str())
                .is_some_and(|n| n.ends_with(".model.json"))
            {
                out.push(path);
            }
        }
    }
    let mut files = Vec::new();
    walk(&root().join("fixtures"), &mut files);
    walk(&root().join("validation"), &mut files);
    files.sort();
    files
}
