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

fn git(root: &Path, arguments: &[&str]) -> Option<String> {
    let output = Command::new("git")
        .arg("-C")
        .arg(root)
        .args(arguments)
        .output()
        .ok()?;
    output
        .status
        .success()
        .then(|| String::from_utf8_lossy(&output.stdout).into_owned())
}

/// Sets `head` (the commit checked out at `root`) and `working_tree_dirty` (whether anything under
/// [`CODE_PATHS`] differs from it, untracked files included) on a report; both are `null` where
/// git cannot answer.
pub fn stamp(report: &mut serde_json::Value, root: &Path) {
    let head = git(root, &["rev-parse", "HEAD"]).map(|head| head.trim().to_string());
    let mut status = vec!["status", "--porcelain", "--"];
    status.extend(CODE_PATHS);
    let dirty = git(root, &status).map(|status| !status.trim().is_empty());
    report["head"] = serde_json::json!(head);
    report["working_tree_dirty"] = serde_json::json!(dirty);
}
