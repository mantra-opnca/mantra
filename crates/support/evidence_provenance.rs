//! The revision a study's report was computed at (issue #279): the Rust half of
//! `validation/scripts/evidence_provenance.py`, which states the rule.
//!
//! Not a crate. An example or a test that writes a committed report includes it by path, the same
//! line from any crate's `examples/` or `tests/`:
//!
//! ```ignore
//! #[path = "../../support/evidence_provenance.rs"]
//! mod evidence_provenance;
//! ```
//!
//! and calls [`stamp`] on its payload before any work, so the stamp describes the tree the binary
//! was built from. Run such an example through `cargo run`: a stale binary under `target/` would
//! be stamped with a revision it was not built at.
//!
//! Under `just validation` the stamp is the run's, read from [`PIN_VARIABLE`] (issue #321), and git
//! is asked with `--no-optional-locks`, so asking never writes the index.

use std::path::Path;
use std::process::Command;

/// What a result computed by the workspace can depend on. `test_evidence_provenance.py` holds
/// this equal to the Python list.
pub const CODE_PATHS: [&str; 6] = [
    "crates",
    "Cargo.toml",
    "Cargo.lock",
    "rust-toolchain.toml",
    "fixtures",
    ":(glob)validation/**/fixtures/**",
];

/// The stamp of a whole validation run, written by `evidence_provenance.py`'s `pin`.
pub const PIN_VARIABLE: &str = "MANTRA_EVIDENCE_PROVENANCE";

fn git(root: &Path, arguments: &[&str]) -> Option<String> {
    let output = Command::new("git")
        .arg("-C")
        .arg(root)
        .arg("--no-optional-locks")
        .args(arguments)
        .output()
        .ok()?;
    output
        .status
        .success()
        .then(|| String::from_utf8_lossy(&output.stdout).into_owned())
}

/// `(head, working_tree_dirty)` of a pin for a Rust example at `root` (its `code` answer), or
/// `None` where the text is not one or was taken at another tree.
fn pinned(text: &str, root: &Path) -> Option<(serde_json::Value, serde_json::Value)> {
    let value: serde_json::Value = serde_json::from_str(text).ok()?;
    let pinned_root = Path::new(value.get("root")?.as_str()?)
        .canonicalize()
        .ok()?;
    if pinned_root != root.canonicalize().ok()? {
        return None;
    }
    let head = value.get("head")?;
    let dirty = value.get("working_tree_dirty")?.get("code")?;
    let well_formed =
        (head.is_null() || head.is_string()) && (dirty.is_null() || dirty.is_boolean());
    well_formed.then(|| (head.clone(), dirty.clone()))
}

/// Sets `head` (the commit checked out at `root`) and `working_tree_dirty` (whether anything under
/// [`CODE_PATHS`] differs from it, untracked files included) on a report; both are `null` where
/// git cannot answer. A validation run's pin answers instead where one is set.
pub fn stamp(report: &mut serde_json::Value, root: &Path) {
    if let Some((head, dirty)) = std::env::var(PIN_VARIABLE)
        .ok()
        .and_then(|text| pinned(&text, root))
    {
        report["head"] = head;
        report["working_tree_dirty"] = dirty;
        return;
    }
    let head = git(root, &["rev-parse", "HEAD"]).map(|head| head.trim().to_string());
    let mut status = vec!["status", "--porcelain", "--"];
    status.extend(CODE_PATHS);
    let dirty = git(root, &status).map(|status| !status.trim().is_empty());
    report["head"] = serde_json::json!(head);
    report["working_tree_dirty"] = serde_json::json!(dirty);
}

#[cfg(test)]
mod pin_tests {
    use super::pinned;
    use serde_json::json;

    #[test]
    fn a_pin_answers_with_its_code_stamp_for_its_own_tree_and_anything_else_is_not_one() {
        let here = std::env::current_dir().unwrap();
        let root = serde_json::to_string(here.to_str().unwrap()).unwrap();
        let pin = format!(
            r#"{{"root": {root}, "head": "abc", "working_tree_dirty": {{"code": false, "scripts": true}}}}"#
        );
        assert_eq!(pinned(&pin, &here), Some((json!("abc"), json!(false))));
        let unknown = format!(
            r#"{{"root": {root}, "head": null, "working_tree_dirty": {{"code": null, "scripts": null}}}}"#
        );
        assert_eq!(pinned(&unknown, &here), Some((json!(null), json!(null))));
        // Another tree's pin, as a test stamping a throwaway repository inside a run would see.
        assert_eq!(pinned(&pin, &std::env::temp_dir()), None);
        for text in [
            String::new(),
            "not json".into(),
            r#"{"head": "abc", "working_tree_dirty": {"code": false}}"#.into(),
            format!(r#"{{"root": {root}, "head": "abc", "working_tree_dirty": false}}"#),
            format!(r#"{{"root": {root}, "head": 7, "working_tree_dirty": {{"code": false}}}}"#),
            format!(r#"{{"root": {root}, "head": "abc", "working_tree_dirty": {{"code": "no"}}}}"#),
        ] {
            assert_eq!(pinned(&text, &here), None, "{text}");
        }
    }
}
