//! A bundle write that cannot complete leaves nothing behind it, neither the target nor its
//! staging directory, and says which step failed; and a bundle whose model file is gone is
//! refused by the verifier naming that file, with no model check reported on bytes it does not
//! have.

use mantra_interop::bundle::{
    verify_run_bundle, BundleEnvironment, RunBundleBuilder, RunBundleStatus,
};
use std::fs;
use std::path::{Path, PathBuf};

fn fixture(name: &str) -> Vec<u8> {
    fs::read(format!(
        "{}/../../fixtures/{name}",
        env!("CARGO_MANIFEST_DIR")
    ))
    .unwrap()
}

fn scratch(label: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "mantra-interop-failures-{label}-{}",
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir
}

fn builder() -> RunBundleBuilder {
    RunBundleBuilder::new(
        "run-failures",
        "fit",
        RunBundleStatus::Success,
        BundleEnvironment {
            os: "macos".into(),
            arch: "aarch64".into(),
            rustc_version: "rustc 1.98.0".into(),
            cli_args: vec!["mantra".into(), "fit".into()],
            git_commit: None,
            frontend: None,
        },
        fixture("one_compartment_oral.model.json"),
        fixture("one_compartment_oral.events.json"),
        b"{}".to_vec(),
    )
    .with_created_at("2026-10-25T12:00:00Z")
}

/// Every entry of `dir`, by name.
fn entries(dir: &Path) -> Vec<String> {
    let mut names: Vec<String> = fs::read_dir(dir)
        .unwrap()
        .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
        .collect();
    names.sort();
    names
}

#[test]
fn a_write_that_fails_part_way_leaves_no_target_and_no_staging_directory() {
    let dir = scratch("paths");
    // The events (then the policy) would be written under the model file, as if it were a
    // directory: the write fails after the model was written into staging.
    for second in ["events", "policy"] {
        let mut failing = builder();
        let under_model = "model/package.json/inner.json".to_string();
        match second {
            "events" => failing.events_relative_path = under_model,
            _ => failing.runtime_policy_relative_path = under_model,
        }
        let target = dir.join(format!("bundle-{second}"));
        let error = failing
            .write_atomically(&target, false)
            .expect_err("a file cannot hold a file");
        // The filesystem's refusal, as an I/O error, not a validation of the request.
        assert!(
            matches!(error, mantra_types::MantraError::Io(_)),
            "{second}: {error:?}"
        );
        assert!(!target.exists(), "{second}: a partial bundle was left");
        assert!(entries(&dir).is_empty(), "{second}: {:?}", entries(&dir));
    }
    let _ = fs::remove_dir_all(dir);
}

#[cfg(unix)]
#[test]
fn a_commit_onto_a_dangling_link_fails_by_name_and_removes_its_staging() {
    let dir = scratch("commit");
    let target = dir.join("bundle");
    std::os::unix::fs::symlink(dir.join("nowhere"), &target).unwrap();
    assert!(!target.exists(), "a dangling link does not exist as a path");
    let error = builder()
        .write_atomically(&target, false)
        .expect_err("a directory cannot be renamed over a link");
    assert!(
        error
            .to_string()
            .contains("failed to commit staging directory"),
        "{error}"
    );
    // Only the link remains: the staging directory was removed.
    assert_eq!(entries(&dir), ["bundle"]);
    let _ = fs::remove_dir_all(dir);
}

#[test]
fn a_bundle_without_its_model_file_is_refused_naming_the_file() {
    let dir = scratch("verify");
    let bundle = dir.join("bundle");
    builder().write_atomically(&bundle, false).unwrap();
    assert!(verify_run_bundle(&bundle).unwrap().valid);
    fs::remove_file(bundle.join("model/package.json")).unwrap();
    let report = verify_run_bundle(&bundle).unwrap();
    assert!(!report.valid);
    assert!(
        report
            .errors
            .iter()
            .any(|e| e.contains("model/package.json")),
        "{:?}",
        report.errors
    );
    // The model was not read, so nothing is said about its id, hash or compilation.
    assert!(
        report.errors.iter().all(|e| !e.contains("model ID")
            && !e.contains("semantic hash")
            && !e.contains("compile")),
        "{:?}",
        report.errors
    );
    let _ = fs::remove_dir_all(dir);
}

/// An entry the manifest does not track is reported whatever it is: a dangling link inside a
/// bundle is named as untracked, not skipped because it is not a regular file.
#[cfg(unix)]
#[test]
fn a_dangling_link_inside_a_bundle_is_reported_as_untracked() {
    let dir = scratch("dangling");
    let bundle = dir.join("bundle");
    builder().write_atomically(&bundle, false).unwrap();
    assert!(verify_run_bundle(&bundle).unwrap().valid);
    std::os::unix::fs::symlink(dir.join("nowhere"), bundle.join("stray")).unwrap();
    let report = verify_run_bundle(&bundle).unwrap();
    assert!(!report.valid);
    assert!(
        report
            .errors
            .iter()
            .any(|e| e == "untracked file found in bundle: 'stray'"),
        "{:?}",
        report.errors
    );
    let _ = fs::remove_dir_all(dir);
}

#[test]
fn a_manifest_that_names_a_file_outside_its_bundle_is_refused() {
    let dir = scratch("outside");
    let bundle = dir.join("bundle");
    builder().write_atomically(&bundle, false).unwrap();
    // The same bytes, so that nothing but the place is wrong.
    fs::rename(bundle.join("model/package.json"), dir.join("package.json")).unwrap();
    let path = bundle.join("manifest.json");
    let text = fs::read_to_string(&path).unwrap();
    let absolute = dir.join("package.json").display().to_string();
    for (outside, why) in [
        ("../package.json", "leaves the bundle"),
        (&absolute, "is absolute"),
    ] {
        fs::write(&path, text.replace("model/package.json", outside)).unwrap();
        let report = verify_run_bundle(&bundle).unwrap();
        assert!(!report.valid, "{outside}");
        assert!(
            report
                .errors
                .iter()
                .any(|e| e.contains(outside) && e.contains(why)),
            "{:?}",
            report.errors
        );
    }
    let _ = fs::remove_dir_all(dir);
}
