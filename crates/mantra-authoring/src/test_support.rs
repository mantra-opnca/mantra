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

/// One entry of the curated example library (issue #236), as its `example.toml` declares it.
pub struct Example {
    pub slug: String,
    pub model: PathBuf,
    pub events: Option<PathBuf>,
}

/// Every example the library declares (`examples/models/*/example.toml`), by its metadata: the
/// top-level `model` and `events` keys, never a file-name convention or a count (issue #407).
pub fn examples() -> Vec<Example> {
    let library = root().join("examples/models");
    let mut out = Vec::new();
    for entry in std::fs::read_dir(&library).unwrap() {
        let dir = entry.unwrap().path();
        let Ok(toml) = std::fs::read_to_string(dir.join("example.toml")) else {
            continue;
        };
        // The top-level table ends at the first `[section]`; its keys are `key = "value"`.
        let value = |key: &str| -> Option<String> {
            toml.lines()
                .take_while(|line| !line.trim_start().starts_with('['))
                .find_map(|line| {
                    let (k, v) = line.split_once('=')?;
                    (k.trim() == key).then(|| v.trim().trim_matches('"').to_string())
                })
        };
        let model = value("model").unwrap_or_else(|| panic!("{}: no model", dir.display()));
        out.push(Example {
            slug: value("slug").unwrap_or_else(|| dir.display().to_string()),
            model: dir.join(model),
            events: value("events").map(|events| dir.join(events)),
        });
    }
    out.sort_by(|a, b| a.slug.cmp(&b.slug));
    out
}
