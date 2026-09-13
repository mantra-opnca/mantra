use serde_json::Value;
use std::fs;
use std::path::PathBuf;
use std::process::Command;

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn temporary_bundle_dir(label: &str) -> PathBuf {
    std::env::temp_dir().join(format!("mantra-bundle-{label}-{}", std::process::id()))
}

#[test]
fn fit_cli_writes_atomic_run_bundle_and_verify_succeeds() {
    let bundle_dir = temporary_bundle_dir("fit-test");
    let _ = fs::remove_dir_all(&bundle_dir);

    // 1. Run fit with --bundle
    let status = Command::new(env!("CARGO_BIN_EXE_mantra"))
        .current_dir(root())
        .args([
            "fit",
            "validation/basic/fixtures/simple_initial.model.json",
            "validation/basic/fixtures/simple_population.events.json",
            "--max-iterations",
            "5",
            "--bundle",
        ])
        .arg(&bundle_dir)
        .status()
        .unwrap();
    assert!(status.success());

    // 2. Check layout
    assert!(bundle_dir.join("manifest.json").exists());
    assert!(bundle_dir.join("model/package.json").exists());
    assert!(bundle_dir.join("events.json").exists());
    assert!(bundle_dir.join("runtime-policy.json").exists());
    assert!(bundle_dir.join("configuration.json").exists());
    assert!(bundle_dir.join("estimates.json").exists());
    assert!(bundle_dir.join("subject-results.json").exists());
    assert!(bundle_dir.join("uncertainty-request.json").exists());
    assert!(bundle_dir.join("parameter-uncertainty.json").exists());

    // 3. Verify manifest JSON schema validity
    let manifest: Value =
        serde_json::from_slice(&fs::read(bundle_dir.join("manifest.json")).unwrap()).unwrap();
    assert_eq!(manifest["schema_version"], "mantra.run-bundle/v1alpha1");
    assert_eq!(manifest["command"], "fit");
    assert_eq!(manifest["model"]["path"], "model/package.json");
    assert_eq!(manifest["events"]["path"], "events.json");
    let estimates: Value =
        serde_json::from_slice(&fs::read(bundle_dir.join("estimates.json")).unwrap()).unwrap();
    assert_eq!(
        estimates["uncertainty"]["schema_version"],
        "mantra.parameter-uncertainty-report/v1alpha1"
    );
    assert_eq!(estimates["uncertainty"]["counts"]["requested"], 0);
    assert!(estimates["uncertainty"]["qualification"]["d_ofv"].is_null());

    let schema_bytes = fs::read(root().join("schemas/run-bundle-manifest.schema.json")).unwrap();
    let schema: Value = serde_json::from_slice(&schema_bytes).unwrap();
    let validator = jsonschema::draft202012::new(&schema).unwrap();
    assert!(
        validator.is_valid(&manifest),
        "manifest must validate against schema"
    );

    // 4. Run verify-bundle CLI command
    let verify_status = Command::new(env!("CARGO_BIN_EXE_mantra"))
        .current_dir(root())
        .args(["verify-bundle"])
        .arg(&bundle_dir)
        .status()
        .unwrap();
    assert!(verify_status.success());

    // 5. Attempting to fit without --overwrite must fail safely
    let reject_dup = Command::new(env!("CARGO_BIN_EXE_mantra"))
        .current_dir(root())
        .args([
            "fit",
            "validation/basic/fixtures/simple_initial.model.json",
            "validation/basic/fixtures/simple_population.events.json",
            "--max-iterations",
            "2",
            "--bundle",
        ])
        .arg(&bundle_dir)
        .output()
        .unwrap();
    assert!(!reject_dup.status.success());
    let stderr = String::from_utf8_lossy(&reject_dup.stderr);
    assert!(stderr.contains("already exists"));

    // 6. Fitting with --overwrite must succeed
    let overwrite_status = Command::new(env!("CARGO_BIN_EXE_mantra"))
        .current_dir(root())
        .args([
            "fit",
            "validation/basic/fixtures/simple_initial.model.json",
            "validation/basic/fixtures/simple_population.events.json",
            "--max-iterations",
            "2",
            "--overwrite",
            "--bundle",
        ])
        .arg(&bundle_dir)
        .status()
        .unwrap();
    assert!(overwrite_status.success());

    // 7. Verify again after overwrite
    let verify_after_overwrite = Command::new(env!("CARGO_BIN_EXE_mantra"))
        .current_dir(root())
        .args(["verify-bundle"])
        .arg(&bundle_dir)
        .status()
        .unwrap();
    assert!(verify_after_overwrite.success());

    // 8. Tamper with estimates.json -> verify-bundle must fail with non-zero exit code
    let estimates_path = bundle_dir.join("estimates.json");
    fs::write(&estimates_path, b"{\"tampered\": true}").unwrap();

    let tampered_output = Command::new(env!("CARGO_BIN_EXE_mantra"))
        .current_dir(root())
        .args(["verify-bundle"])
        .arg(&bundle_dir)
        .output()
        .unwrap();
    assert!(!tampered_output.status.success());
    let report: Value = serde_json::from_slice(&tampered_output.stdout).unwrap();
    assert_eq!(report["valid"], false);
    let errors = report["errors"].as_array().unwrap();
    assert!(errors
        .iter()
        .any(|e| e.as_str().unwrap().contains("SHA-256 mismatch")
            && e.as_str().unwrap().contains("estimates.json")));

    let _ = fs::remove_dir_all(&bundle_dir);
}

#[test]
fn fit_cli_with_optimizer_bfgs_writes_bundle() {
    let bundle_dir = temporary_bundle_dir("fit-bfgs-test");
    let _ = fs::remove_dir_all(&bundle_dir);

    let status = Command::new(env!("CARGO_BIN_EXE_mantra"))
        .current_dir(root())
        .args([
            "fit",
            "validation/basic/fixtures/simple_initial.model.json",
            "validation/basic/fixtures/simple_population.events.json",
            "--max-iterations",
            "2",
            "--optimizer",
            "bfgs",
            "--bundle",
        ])
        .arg(&bundle_dir)
        .status()
        .unwrap();
    assert!(status.success());

    assert!(bundle_dir.join("manifest.json").exists());
    assert!(bundle_dir.join("estimates.json").exists());

    let estimates: Value =
        serde_json::from_slice(&fs::read(bundle_dir.join("estimates.json")).unwrap()).unwrap();
    assert_eq!(estimates["optimizer"], "damped_bfgs_product_manifold");

    let _ = fs::remove_dir_all(&bundle_dir);
}

#[test]
fn fit_cli_with_optimizer_rbfgs_and_eta_optimizer_fisher_scoring_writes_bundle() {
    let bundle_dir = temporary_bundle_dir("fit-rbfgs-test");
    let _ = fs::remove_dir_all(&bundle_dir);

    let status = Command::new(env!("CARGO_BIN_EXE_mantra"))
        .current_dir(root())
        .args([
            "fit",
            "validation/basic/fixtures/simple_initial.model.json",
            "validation/basic/fixtures/simple_population.events.json",
            "--max-iterations",
            "2",
            "--optimizer",
            "rbfgs",
            "--eta-optimizer",
            "fisher-scoring",
            "--bundle",
        ])
        .arg(&bundle_dir)
        .status()
        .unwrap();
    assert!(status.success());

    assert!(bundle_dir.join("manifest.json").exists());
    assert!(bundle_dir.join("estimates.json").exists());
    assert!(bundle_dir.join("runtime-policy.json").exists());

    let estimates: Value =
        serde_json::from_slice(&fs::read(bundle_dir.join("estimates.json")).unwrap()).unwrap();
    assert_eq!(estimates["optimizer"], "damped_rbfgs_product_manifold");

    let policy: Value =
        serde_json::from_slice(&fs::read(bundle_dir.join("runtime-policy.json")).unwrap()).unwrap();
    assert_eq!(policy["eta_optimizer"], "fisher_scoring");

    let _ = fs::remove_dir_all(&bundle_dir);
}

#[test]
fn fit_cli_writes_atomic_run_bundle_with_rtr_optimizer() {
    let bundle_dir = temporary_bundle_dir("fit-rtr-test");
    let _ = fs::remove_dir_all(&bundle_dir);

    let status = Command::new(env!("CARGO_BIN_EXE_mantra"))
        .current_dir(root())
        .args([
            "fit",
            "validation/basic/fixtures/simple_initial.model.json",
            "validation/basic/fixtures/simple_population.events.json",
            "--max-iterations",
            "2",
            "--optimizer",
            "riemannian-trust-region",
            "--bundle",
        ])
        .arg(&bundle_dir)
        .status()
        .unwrap();
    assert!(status.success());

    assert!(bundle_dir.join("manifest.json").exists());
    assert!(bundle_dir.join("estimates.json").exists());

    let estimates: Value =
        serde_json::from_slice(&fs::read(bundle_dir.join("estimates.json")).unwrap()).unwrap();
    assert_eq!(
        estimates["optimizer"],
        "riemannian_trust_region_product_manifold"
    );

    let _ = fs::remove_dir_all(&bundle_dir);
}

/// Issue #152: `--optimizer riemannian-trust-region` combined with
/// `--laplace-gradient-backend implicit-adjoint` must succeed (this combination was previously
/// rejected — issue #89 — before RTR's matrix-free `RtrHessianAction` was wired in) and the bundle
/// must record which backend the run used.
#[test]
fn fit_cli_writes_atomic_run_bundle_with_rtr_optimizer_and_implicit_adjoint_backend() {
    let bundle_dir = temporary_bundle_dir("fit-rtr-implicit-adjoint-test");
    let _ = fs::remove_dir_all(&bundle_dir);

    let status = Command::new(env!("CARGO_BIN_EXE_mantra"))
        .current_dir(root())
        .args([
            "fit",
            "validation/basic/fixtures/simple_initial.model.json",
            "validation/basic/fixtures/simple_population.events.json",
            "--max-iterations",
            "2",
            "--optimizer",
            "riemannian-trust-region",
            "--laplace-gradient-backend",
            "implicit-adjoint",
            "--bundle",
        ])
        .arg(&bundle_dir)
        .status()
        .unwrap();
    assert!(status.success());

    assert!(bundle_dir.join("manifest.json").exists());
    assert!(bundle_dir.join("estimates.json").exists());
    assert!(bundle_dir.join("runtime-policy.json").exists());

    let estimates: Value =
        serde_json::from_slice(&fs::read(bundle_dir.join("estimates.json")).unwrap()).unwrap();
    assert_eq!(
        estimates["optimizer"],
        "riemannian_trust_region_product_manifold"
    );

    let policy: Value =
        serde_json::from_slice(&fs::read(bundle_dir.join("runtime-policy.json")).unwrap()).unwrap();
    assert_eq!(policy["laplace_gradient_backend"], "implicit_adjoint");

    let _ = fs::remove_dir_all(&bundle_dir);
}
