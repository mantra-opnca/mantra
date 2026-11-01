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

/// Issue #267: `verify-bundle` only checks a bundle against its own manifest, so the committed
/// `validation/run-bundle/golden_bundle` drifted behind the runtime policy unnoticed. Refit with
/// the golden bundle's own command and compare: policy-bound artifacts must match exactly, numeric
/// artifacts must match in shape and to a relative tolerance, and the manifest must agree on every
/// field that is not a timestamp, an environment record, or the hash of a tolerance-compared file.
const GOLDEN_DRIFT_HINT: &str = "validation/run-bundle/golden_bundle is stale; regenerate it with \
    the golden-bundle `mantra fit` step of `just validation` and commit the result";

fn read_json(path: &std::path::Path) -> Value {
    serde_json::from_slice(&fs::read(path).unwrap_or_else(|e| panic!("{}: {e}", path.display())))
        .unwrap_or_else(|e| panic!("{}: {e}", path.display()))
}

/// Structural equality with numbers compared at `rel_tol` (plus a tiny absolute floor); returns
/// the JSON path of the first difference.
fn json_diff(a: &Value, b: &Value, rel_tol: f64, path: &str) -> Option<String> {
    match (a, b) {
        (Value::Number(x), Value::Number(y)) => {
            let (x, y) = (x.as_f64().unwrap(), y.as_f64().unwrap());
            let scale = x.abs().max(y.abs());
            ((x - y).abs() > rel_tol * scale + 1e-12).then(|| format!("{path}: {x} vs {y}"))
        }
        (Value::Array(x), Value::Array(y)) => {
            if x.len() != y.len() {
                return Some(format!("{path}: length {} vs {}", x.len(), y.len()));
            }
            x.iter()
                .zip(y)
                .enumerate()
                .find_map(|(i, (x, y))| json_diff(x, y, rel_tol, &format!("{path}[{i}]")))
        }
        (Value::Object(x), Value::Object(y)) => {
            if let Some(key) = x.keys().find(|k| !y.contains_key(*k)) {
                return Some(format!("{path}.{key}: only in committed bundle"));
            }
            if let Some(key) = y.keys().find(|k| !x.contains_key(*k)) {
                return Some(format!("{path}.{key}: only in fresh bundle"));
            }
            x.iter()
                .find_map(|(k, v)| json_diff(v, &y[k], rel_tol, &format!("{path}.{k}")))
        }
        _ => (a != b).then(|| format!("{path}: {a} vs {b}")),
    }
}

#[test]
fn committed_golden_bundle_matches_a_fresh_fit_under_the_current_policy() {
    let golden = root().join("validation/run-bundle/golden_bundle");
    let fresh = temporary_bundle_dir("golden-drift");
    let _ = fs::remove_dir_all(&fresh);

    let status = Command::new(env!("CARGO_BIN_EXE_mantra"))
        .current_dir(root())
        .args([
            "fit",
            "validation/basic/fixtures/simple_initial.model.json",
            "validation/basic/fixtures/simple_population.events.json",
            "--max-iterations",
            "30",
            "--bundle",
        ])
        .arg(&fresh)
        .status()
        .unwrap();
    assert!(status.success());

    for exact in [
        "runtime-policy.json",
        "configuration.json",
        "uncertainty-request.json",
        "model/package.json",
        "events.json",
    ] {
        if let Some(d) = json_diff(
            &read_json(&golden.join(exact)),
            &read_json(&fresh.join(exact)),
            0.0,
            exact,
        ) {
            panic!("{exact} differs: {d}\n{GOLDEN_DRIFT_HINT}");
        }
    }
    // `fitted_model_hash` hashes the fitted model, whose numbers are compared at the tolerance:
    // another platform's math library moves their last bits (issue #294), and with them the hash.
    // The fresh hash must be the fitted package's own, and the committed one wherever the two
    // fitted models are the same numbers.
    let fitted_model =
        |bundle: &std::path::Path| read_json(&bundle.join("estimates.json"))["model"].clone();
    let mut fresh_package =
        mantra_api::model::load_model_package(&fs::read(fresh.join("model/package.json")).unwrap())
            .unwrap()
            .package;
    fresh_package.scientific_model = serde_json::from_value(fitted_model(&fresh)).unwrap();
    let uncertainty = [&golden, &fresh].map(|bundle| {
        let mut report = read_json(&bundle.join("parameter-uncertainty.json"));
        let hash = report["fitted_model_hash"].take();
        (report, hash)
    });
    assert_eq!(
        uncertainty[1].1,
        fresh_package.semantic_hash().unwrap(),
        "the fresh bundle's fitted_model_hash is not its fitted package's semantic hash"
    );
    if fitted_model(&golden) == fitted_model(&fresh) {
        assert_eq!(uncertainty[0].1, uncertainty[1].1, "{GOLDEN_DRIFT_HINT}");
    }
    // `estimates.json` repeats the report's hash under `uncertainty`.
    let [golden_estimates, fresh_estimates] = [&golden, &fresh].map(|bundle| {
        let mut estimates = read_json(&bundle.join("estimates.json"));
        let hash = estimates["uncertainty"]["fitted_model_hash"].take();
        // The fit's own diagnostics name the fitted package by the same hash (issue #255).
        let diagnostics_hash = estimates["diagnostics"]["model_hash"].take();
        assert_eq!(
            diagnostics_hash, hash,
            "the fit's diagnostics do not name the fitted package"
        );
        (estimates, hash)
    });
    assert_eq!(golden_estimates.1, uncertainty[0].1);
    assert_eq!(fresh_estimates.1, uncertainty[1].1);
    let [(golden_uncertainty, _), (fresh_uncertainty, _)] = uncertainty;
    for (numeric, golden_value, fresh_value) in [
        ("estimates.json", golden_estimates.0, fresh_estimates.0),
        (
            "parameter-uncertainty.json",
            golden_uncertainty,
            fresh_uncertainty,
        ),
    ] {
        if let Some(d) = json_diff(&golden_value, &fresh_value, 1e-6, numeric) {
            panic!("{numeric} differs: {d}\n{GOLDEN_DRIFT_HINT}");
        }
    }

    let (mut g, mut f) = (
        read_json(&golden.join("manifest.json")),
        read_json(&fresh.join("manifest.json")),
    );
    for manifest in [&mut g, &mut f] {
        let m = manifest.as_object_mut().unwrap();
        for key in ["bundle_id", "created_at", "environment"] {
            m.remove(key);
        }
        // Hashes and sizes of tolerance-compared files legitimately vary with float noise.
        for artifact in m["artifacts"].as_array_mut().unwrap() {
            if [
                "estimates",
                "parameter-uncertainty",
                "subject-results",
                "diagnostics",
            ]
            .contains(&artifact["name"].as_str().unwrap())
            {
                artifact.as_object_mut().unwrap().remove("sha256");
                artifact.as_object_mut().unwrap().remove("size_bytes");
            }
        }
    }
    if let Some(d) = json_diff(&g, &f, 0.0, "manifest.json") {
        panic!("manifest.json differs: {d}\n{GOLDEN_DRIFT_HINT}");
    }

    let _ = fs::remove_dir_all(&fresh);
}
