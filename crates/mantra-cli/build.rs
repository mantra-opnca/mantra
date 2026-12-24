//! The commit the binary is built from (issue #465), for `mantra commands` and `mantra --version
//! --verbose`.
//!
//! `MANTRA_BUILD_COMMIT` is the commit's full hash and `MANTRA_BUILD_TREE` is `clean` or
//! `modified`: whether the files the build reads (this package's and its path dependencies'
//! sources and manifests, the workspace manifest and lock file, `docs/references`) are the commit's
//! own. Both are `unknown` where git, or a repository that tracks this package, is absent.
//!
//! The script runs again only when one of those files or the checked-out commit changes. Cargo
//! runs a script on every build when it watches a path that does not exist, so none is.

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};
use std::process::Command;

fn main() {
    let package = PathBuf::from(std::env::var_os("CARGO_MANIFEST_DIR").expect("set by cargo"));
    let inputs = inputs(&package);
    println!("cargo:rerun-if-changed=build.rs");
    for input in &inputs {
        println!("cargo:rerun-if-changed={}", input.display());
    }
    let (commit, tree) = identity(&package, &inputs)
        .unwrap_or_else(|| ("unknown".to_string(), "unknown".to_string()));
    println!("cargo:rustc-env=MANTRA_BUILD_COMMIT={commit}");
    println!("cargo:rustc-env=MANTRA_BUILD_TREE={tree}");
}

/// `git arguments` in `package`; `None` where it does not run or does not succeed. It takes no
/// lock, so a build never stands in the way of the user's own git.
fn git(package: &Path, arguments: &[&str]) -> Option<String> {
    let output = Command::new("git")
        .arg("--no-optional-locks")
        .args(arguments)
        .current_dir(package)
        .output()
        .ok()?;
    output
        .status
        .success()
        .then(|| String::from_utf8(output.stdout).ok())?
        .map(|text| text.trim_end().to_string())
}

fn identity(package: &Path, inputs: &BTreeSet<PathBuf>) -> Option<(String, String)> {
    // A source archive unpacked inside some other repository is not that repository's commit.
    git(package, &["ls-files", "--error-unmatch", "Cargo.toml"])?;
    let commit = git(package, &["rev-parse", "--verify", "HEAD^{commit}"])?;
    // HEAD changes on a checkout and its log on a commit; a repository that keeps no log has the
    // branch's own file, or the packed one.
    let present = |name: &str| {
        let path = package.join(git(package, &["rev-parse", "--git-path", name])?);
        path.exists().then_some(path)
    };
    let mut watched = vec![present("HEAD"), present("logs/HEAD")];
    if watched[1].is_none() {
        let branch = git(package, &["symbolic-ref", "--quiet", "HEAD"]);
        watched.push(branch.and_then(|branch| present(&branch)));
        watched.push(present("packed-refs"));
    }
    for path in watched.into_iter().flatten() {
        println!("cargo:rerun-if-changed={}", path.display());
    }
    let mut arguments = vec!["status", "--porcelain", "--"];
    let paths: Vec<&str> = inputs.iter().filter_map(|path| path.to_str()).collect();
    if paths.len() != inputs.len() {
        return Some((commit, "unknown".to_string()));
    }
    arguments.extend(paths);
    let tree = match git(package, &arguments) {
        Some(changes) if changes.is_empty() => "clean",
        Some(_) => "modified",
        None => "unknown",
    };
    Some((commit, tree.to_string()))
}

/// The files and directories the build reads, those that exist.
fn inputs(package: &Path) -> BTreeSet<PathBuf> {
    let mut packages = BTreeSet::new();
    let mut open = vec![package.to_path_buf()];
    while let Some(directory) = open.pop() {
        let Ok(directory) = directory.canonicalize() else {
            continue;
        };
        if packages.insert(directory.clone()) {
            open.extend(path_dependencies(&directory));
        }
    }
    let workspace = package.join("../..");
    packages
        .iter()
        .flat_map(|package| ["Cargo.toml", "build.rs", "src"].map(|name| package.join(name)))
        .chain(["Cargo.toml", "Cargo.lock", "docs/references"].map(|name| workspace.join(name)))
        .filter_map(|path| path.canonicalize().ok())
        .collect()
}

/// The path dependencies a manifest declares outside its dev-dependencies, each on one line as
/// this workspace writes them.
fn path_dependencies(package: &Path) -> Vec<PathBuf> {
    let manifest = std::fs::read_to_string(package.join("Cargo.toml")).unwrap_or_default();
    let mut section = "";
    let mut found = Vec::new();
    for line in manifest.lines().map(str::trim) {
        if line.starts_with('[') {
            section = line;
        } else if section.ends_with("dependencies]") && !section.contains("dev-dependencies") {
            if let Some((_, rest)) = line.split_once("path = \"") {
                found.extend(rest.split('"').next().map(|path| package.join(path)));
            }
        }
    }
    found
}
