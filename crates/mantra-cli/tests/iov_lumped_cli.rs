//! `iov_lumped` (issue #183): the masked-eta lumped IOV representation is reachable through
//! ordinary `mantra fit`/`uncertainty`/`diagnostics` as a single-level plan — no occasion-level
//! fitter (`iov_lumped`'s own design premise: it needs no new CLI surface at all). These tests are the CLI-level regression
//! coverage that never existed through rounds 1-3 (all prior evidence was manual `cargo run`
//! commands recorded in `validation/iov_lumped_eta/README.md`).

use serde_json::Value;
use std::path::PathBuf;
use std::process::Command;

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

const MODEL: &str = "fixtures/one_compartment_oral_iov_lumped.model.json";
const EVENTS: &str = "fixtures/one_compartment_oral_iov_lumped.events.json";
const BOTH_DECLARED_MODEL: &str =
    "fixtures/one_compartment_oral_iov_lumped_and_occasion_block.model.json";
const EXPECTED_BLOCK_PRODUCT_REQUEST: &str =
    "validation/iov_lumped_eta/fixtures/expected_block_product.uncertainty-request.json";
const FULL_OBSERVED_LAPLACE_HESSIAN_REQUEST: &str =
    "validation/iov_lumped_eta/fixtures/full_observed_laplace_hessian.uncertainty-request.json";

fn run_mantra(args: &[&str]) -> std::process::Output {
    Command::new(env!("CARGO_BIN_EXE_mantra"))
        .current_dir(root())
        .args(args)
        .output()
        .unwrap()
}

fn fit_iov_lumped(optimizer: Option<&str>) -> Value {
    let mut args = vec![
        "fit",
        MODEL,
        EVENTS,
        "--max-iterations",
        "5",
        "--no-uncertainty",
    ];
    if let Some(optimizer) = optimizer {
        args.push("--optimizer");
        args.push(optimizer);
    }
    let output = run_mantra(&args);
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    serde_json::from_slice(&output.stdout).unwrap()
}

/// Fails under: `mantra fit`'s default optimizer (`rtr`) regressing on an `iov_lumped` model —
/// this is the feature's own core premise (issue #183 round 3: "ordinary `mantra fit` covers
/// IOV"), so a regression here is a regression against the reason this representation exists.
#[test]
fn fit_default_optimizer_reaches_an_iov_lumped_model() {
    let result = fit_iov_lumped(None);
    assert_eq!(
        result["optimizer"].as_str().unwrap(),
        "riemannian_trust_region_product_manifold"
    );
}

/// Fails under: any of the 8 `--optimizer` values silently regressing for an `iov_lumped` model.
/// Round 3 fixed the shared `mantra-information` dispatch sites `rtr`/`expected_block_product`
/// depend on; by code trace every other optimizer already routes through the same fixed sites or
/// never touched the guarded path — this is the empirical confirmation at the CLI layer (the
/// `mantra-fit` unit test `fit_with_optimizer_dispatches_all_variants_for_an_iov_lumped_model` is
/// the cheaper, primary check; this one additionally exercises the CLI's own
/// `--optimizer`-string-to-`OptimizerKind` parsing and `RuntimePolicy` assembly for this model).
#[test]
fn fit_every_optimizer_reaches_an_iov_lumped_model_via_cli() {
    for kind in mantra_api::fit::OptimizerKind::ALL {
        // The first-order recovery step optimizes another objective and returns a stage
        // result, not a marginal fit (issue #305; `tests/first_order_recovery.rs`).
        if !kind.fits_marginal_objective() {
            continue;
        }
        // A penalized fit needs coefficients to penalize (issue #368): `tests/group_lasso_catalog.rs`.
        if kind.is_penalized() {
            continue;
        }
        let optimizer = kind.name();
        let mut args = vec![
            "fit",
            MODEL,
            EVENTS,
            "--optimizer",
            optimizer,
            "--max-iterations",
            "3",
            "--no-uncertainty",
        ];
        // A population search (issue #306) needs its request; this model has CL, V and Ka too.
        match kind {
            mantra_api::fit::OptimizerKind::Gage => args.extend([
                "--search-request",
                "crates/mantra-cli/tests/fixtures/probe_search_gage.json",
            ]),
            mantra_api::fit::OptimizerKind::CmaEs => args.extend([
                "--search-request",
                "crates/mantra-cli/tests/fixtures/probe_search_cma_es.json",
            ]),
            mantra_api::fit::OptimizerKind::Multistart => args.extend([
                "--search-request",
                "crates/mantra-cli/tests/fixtures/probe_search_multistart.json",
            ]),
            mantra_api::fit::OptimizerKind::Ess => args.extend([
                "--search-request",
                "crates/mantra-cli/tests/fixtures/probe_search_ess.json",
            ]),
            _ => {}
        }
        let output = run_mantra(&args);
        assert!(
            output.status.success(),
            "optimizer {optimizer} failed to reach an iov_lumped model via the CLI: {}",
            String::from_utf8_lossy(&output.stderr)
        );
    }
}

/// Fails under: `expected_block_product_information` regressing to the pre-round-3 state where it
/// silently reached the Newton conditional-mode search with an unmasked eta vector (or now simply
/// erroring instead) for an `iov_lumped` model.
#[test]
fn uncertainty_expected_block_product_reaches_an_iov_lumped_model() {
    let fit_result = fit_iov_lumped(None);
    let fit_result_path = std::env::temp_dir().join(format!(
        "mantra-iov-lumped-cli-ebp-{}.json",
        std::process::id()
    ));
    std::fs::write(&fit_result_path, serde_json::to_vec(&fit_result).unwrap()).unwrap();

    let output = run_mantra(&[
        "uncertainty",
        MODEL,
        EVENTS,
        "--fit-result",
        fit_result_path.to_str().unwrap(),
        "--request",
        EXPECTED_BLOCK_PRODUCT_REQUEST,
    ]);
    let _ = std::fs::remove_file(&fit_result_path);
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let result: Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(
        result["schema_version"],
        "mantra.parameter-uncertainty-report/v1alpha1"
    );
}

/// Sibling of the test above for the `full_observed_laplace_hessian` metric operator — this one
/// was already known-working since round 2's RQ-a study, but had no CLI-level regression test.
#[test]
fn uncertainty_full_observed_laplace_hessian_reaches_an_iov_lumped_model() {
    let fit_result = fit_iov_lumped(None);
    let fit_result_path = std::env::temp_dir().join(format!(
        "mantra-iov-lumped-cli-fohh-{}.json",
        std::process::id()
    ));
    std::fs::write(&fit_result_path, serde_json::to_vec(&fit_result).unwrap()).unwrap();

    let output = run_mantra(&[
        "uncertainty",
        MODEL,
        EVENTS,
        "--fit-result",
        fit_result_path.to_str().unwrap(),
        "--request",
        FULL_OBSERVED_LAPLACE_HESSIAN_REQUEST,
    ]);
    let _ = std::fs::remove_file(&fit_result_path);
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let result: Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(
        result["schema_version"],
        "mantra.parameter-uncertainty-report/v1alpha1"
    );
}

/// Fails under: `PopulationDiagnostics.iov_lumped_groups` (issue #183 round 3) regressing to
/// empty, or its fields drifting from the model's own declaration, for a model reached through the
/// ordinary CLI `diagnostics` path (not just the unit-test path inside `mantra-engine`).
#[test]
fn diagnostics_populates_iov_lumped_groups() {
    let output = run_mantra(&["diagnostics", MODEL, EVENTS]);
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let result: Value = serde_json::from_slice(&output.stdout).unwrap();
    let groups = result["iov_lumped_groups"].as_array().unwrap();
    assert_eq!(groups.len(), 1, "{result}");
    let group = &groups[0];
    assert_eq!(group["declaration"], "CL_IOV");
    assert_eq!(group["parameter"], "CL_i");
    assert_eq!(group["max_groups"], 3);
    assert_eq!(
        group["group_eta_names"],
        serde_json::json!(["ETA_CL_OCC1", "ETA_CL_OCC2", "ETA_CL_OCC3"])
    );
}

/// Fails under: `compile()`'s issue #183 round 3 mutual-exclusivity check (a model declaring both
/// `iov_lumped` and an occasion-level random-effect block) regressing to a silent accept at the
/// CLI layer — the occasion-aware execution path has no `iov_lumped` awareness and would
/// reproduce this feature's own "sum every occasion group's eta" unsoundness through a different
/// door if this were ever allowed through.
#[test]
fn compile_rejects_iov_lumped_and_occasion_block_together() {
    let output = run_mantra(&["diagnostics", BOTH_DECLARED_MODEL, EVENTS]);
    assert!(!output.status.success());
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        stderr.contains("iov_lumped declarations and an occasion-level random-effect block are mutually exclusive"),
        "{stderr}"
    );
}

/// Issue #506, with IIV and IOV on one clearance: the lumped model `add-iov-lumped` writes and the
/// occasion-level model `add-occasion-effect` writes are one model. Both estimate as many
/// parameters and reach one objective, and no occasion effect of the lumped fit, the first
/// included, covaries with anything. With the first occasion's covariances free, the lumped fit
/// had three more coordinates and a lower objective.
#[test]
fn a_lumped_model_and_its_occasion_twin_are_one_model() {
    let dir = std::env::temp_dir().join(format!("mantra-lumped-twin-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let run = |args: &[&str]| -> Value {
        let output = run_mantra(args);
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(output.status.success(), "{args:?}: {stderr}");
        serde_json::from_slice(&output.stdout).unwrap()
    };
    let rule = ["--trigger", "dose", "--sharing", "independent"];
    let rule = [&rule[..], &["--before-first-boundary", "reject"]].concat();
    let fit = |name: &str, edit: &[&str]| -> Value {
        let path = dir.join(format!("{name}.json"));
        let path = path.to_str().unwrap();
        run(&["model", "new", path, "--template", "one_compartment_oral"]);
        let report = run(&[&["model", edit[0], path], &edit[1..], &rule].concat());
        assert_eq!(report["compiles"], true, "{report}");
        let events = "examples/models/iov-occasions/events.json";
        let fit = ["fit", path, events, "--max-iterations", "300"];
        run(&[&fit[..], &["--no-uncertainty"]].concat())
    };
    let variance = ["--variance", "0.04"];
    let lumped = [
        &["add-iov-lumped", "CL_IOV", "CL_i", "--block", "IIV"],
        &variance[..],
    ]
    .concat();
    let lumped = fit(
        "lumped",
        &[
            &lumped[..],
            &["--max-groups", "3", "--effects", "first,second,third"],
        ]
        .concat(),
    );
    let occasion = ["add-occasion-effect", "KAPPA_CL", "CL_i", "--block", "IOV"];
    let occasion = fit("occasion", &[&occasion[..], &variance].concat());
    std::fs::remove_dir_all(&dir).unwrap();

    assert_eq!(lumped["converged"], true);
    assert_eq!(occasion["converged"], true);
    let block = |fit: &Value, k: usize| fit["model"]["random_effects"][k].clone();
    let covariance = |block: &Value| -> Vec<Vec<f64>> {
        serde_json::from_value(block["covariance"].clone()).unwrap()
    };
    let effects = block(&lumped, 0)["effects"].clone();
    assert_eq!(
        effects.as_array().unwrap()[3..],
        ["first", "second", "third"]
    );
    let omega = covariance(&block(&lumped, 0));
    assert_eq!(omega.len(), 6);
    for (occasion, row) in omega.iter().enumerate().skip(3) {
        for (other, cell) in row
            .iter()
            .enumerate()
            .filter(|(other, _)| *other != occasion)
        {
            assert_eq!(*cell, 0.0, "{occasion}, {other}");
        }
    }
    let close = |a: f64, b: f64, tolerance: f64, what: &str| {
        assert!(
            (a - b).abs() < tolerance * b.abs().max(0.01),
            "{what}: {a} and {b}"
        );
    };
    let twin = covariance(&block(&occasion, 0));
    for i in 0..3 {
        for j in 0..=i {
            close(omega[i][j], twin[i][j], 2e-2, "omega");
        }
    }
    close(
        omega[3][3],
        covariance(&block(&occasion, 1))[0][0],
        2e-2,
        "the occasion variance",
    );
    let objective = |fit: &Value| fit["objective"].as_f64().unwrap();
    assert!((objective(&lumped) - objective(&occasion)).abs() < 1e-2);
}
