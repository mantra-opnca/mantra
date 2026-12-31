//! Command arms no other test reaches: a bundle written with no `--output` prints its manifest in
//! place of the report (`sir`, `fit` on a single group tier and on a group chain, a stochastic
//! `simulate`), an exploration's bundle status follows its denominators (`partial` with some failed
//! points, `failed` with none successful), the SHASH flags toggle the kappa diagnostic on occasion
//! and group+occasion models, `project verify` exits with failure on an altered payload, an
//! uncertainty simulation with no bundle prints its report, and `decode` reads a fit result's
//! model in place of the package's.

use serde_json::Value;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

const GEOMETRIC: &str = "validation/geometric_uncertainty";
const GROUP_MODEL: &str = "fixtures/one_compartment_iv_bolus_group_only.model.json";
const GROUP_EVENTS: &str = "fixtures/one_compartment_iv_bolus_group_iov.events.json";
const CHAIN_MODEL: &str = "validation/r_cli_parity/fixtures/group_chain.model.json";
const CHAIN_EVENTS: &str = "validation/r_cli_parity/fixtures/group_chain.events.json";
const IOV_MODEL: &str = "fixtures/one_compartment_oral_iov_formulation.model.json";
const IOV_EVENTS: &str = "fixtures/one_compartment_oral_iov.events.json";
const GROUP_OCCASION_MODEL: &str = "fixtures/one_compartment_iv_bolus_group_iov.model.json";
const EXPLORE: &str = "validation/explore/fixtures";
const STORE_FIXTURE: &str = "validation/project/fixtures/store";
const SIMPLE_MODEL: &str = "validation/basic/fixtures/simple_initial.model.json";
const SIMPLE_EVENTS: &str = "validation/basic/fixtures/simple_population.events.json";

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn scratch(label: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "mantra-bundle-status-{label}-{}",
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir
}

fn mantra(args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_mantra"))
        .current_dir(root())
        .args(args)
        .output()
        .unwrap()
}

fn succeeded(args: &[&str]) -> Output {
    let output = mantra(args);
    assert!(
        output.status.success(),
        "{args:?}: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    output
}

fn read_json(path: impl AsRef<Path>) -> Value {
    serde_json::from_slice(&fs::read(path).unwrap()).unwrap()
}

fn s(path: &Path) -> &str {
    path.to_str().unwrap()
}

/// Runs a bundle-writing command with no `--output`: stdout is the manifest the bundle holds.
fn printed_manifest(args: &[&str], bundle: &Path, command: &str) -> Value {
    let output = succeeded(args);
    let printed: Value = serde_json::from_slice(&output.stdout).unwrap_or_else(|e| {
        panic!(
            "{args:?} printed no JSON: {e}\n{}",
            String::from_utf8_lossy(&output.stdout)
        )
    });
    assert_eq!(printed, read_json(bundle.join("manifest.json")));
    assert_eq!(printed["command"], command);
    printed
}

/// Issue #480: `--mode-search-start` stands in place of the request's field either way, and the
/// report echoes the start that ran.
#[test]
fn the_sir_mode_search_start_flag_replaces_the_request_s() {
    let dir = scratch("sir-start");
    let mut request =
        read_json(root().join("validation/sir/fixtures/conventional.sir-request.json"));
    request["schedule"] = serde_json::json!([{"candidates": 6, "resamples": 3}]);
    let model = format!("{GEOMETRIC}/fixtures/positive_initial.model.json");
    let events = format!("{GEOMETRIC}/fixtures/population.events.json");
    let fit = format!("{GEOMETRIC}/reports/positive_fit.json");
    let mut run = |declared: Option<&str>, flag: Option<&str>| {
        if let Some(start) = declared {
            request["mode_search_start"] = start.into();
        }
        let path = dir.join("request.json");
        fs::write(&path, serde_json::to_vec(&request).unwrap()).unwrap();
        let mut args = vec!["sir", &model, &events, "--fit-result", &fit, "--request"];
        args.push(s(&path));
        args.extend(
            flag.iter()
                .flat_map(|start| ["--mode-search-start", *start]),
        );
        let report: Value = serde_json::from_slice(&succeeded(&args).stdout).unwrap();
        (
            report["request"].get("mode_search_start").cloned(),
            report
                .get("mode_starts")
                .map(|starts| starts["start"].clone()),
        )
    };
    let fitted = Some(Value::from("fitted_modes"));
    assert_eq!(run(None, None), (None, None));
    assert_eq!(
        run(None, Some("fitted-modes")),
        (fitted.clone(), fitted.clone())
    );
    assert_eq!(run(Some("fitted_modes"), None), (fitted.clone(), fitted));
    assert_eq!(run(Some("fitted_modes"), Some("cold")), (None, None));
}

#[test]
fn a_bundle_without_an_output_prints_its_manifest_in_place_of_the_report() {
    let dir = scratch("manifest");

    let mut request =
        read_json(root().join("validation/sir/fixtures/conventional.sir-request.json"));
    request["schedule"] = serde_json::json!([{"candidates": 6, "resamples": 3}]);
    let request_path = dir.join("sir-request.json");
    fs::write(&request_path, serde_json::to_vec(&request).unwrap()).unwrap();
    let bundle = dir.join("sir");
    let model = format!("{GEOMETRIC}/fixtures/positive_initial.model.json");
    let events = format!("{GEOMETRIC}/fixtures/population.events.json");
    let fit = format!("{GEOMETRIC}/reports/positive_fit.json");
    let manifest = printed_manifest(
        &[
            "sir",
            &model,
            &events,
            "--fit-result",
            &fit,
            "--request",
            s(&request_path),
            "--bundle",
            s(&bundle),
        ],
        &bundle,
        "sir-uncertainty",
    );
    // The report travels only in the bundle.
    assert_eq!(
        read_json(bundle.join("sir-report.json"))["candidate_counts"]["requested"],
        6
    );
    assert!(manifest["artifacts"]
        .as_array()
        .unwrap()
        .iter()
        .any(|a| a["name"] == "sir-report"));

    for (label, model, events) in [
        ("group", GROUP_MODEL, GROUP_EVENTS),
        ("chain", CHAIN_MODEL, CHAIN_EVENTS),
    ] {
        let bundle = dir.join(label);
        let manifest = printed_manifest(
            &[
                "fit",
                model,
                events,
                "--max-iterations",
                "2",
                "--no-uncertainty",
                "--bundle",
                s(&bundle),
            ],
            &bundle,
            "fit",
        );
        let names: Vec<&str> = manifest["artifacts"]
            .as_array()
            .unwrap()
            .iter()
            .map(|a| a["name"].as_str().unwrap())
            .collect();
        let closures = if label == "chain" {
            "group-chain-closures"
        } else {
            "group-closures"
        };
        assert_eq!(names, ["estimates", "configuration", closures], "{label}");
    }

    let bundle = dir.join("occasion");
    let manifest = printed_manifest(
        &[
            "fit",
            IOV_MODEL,
            IOV_EVENTS,
            "--max-iterations",
            "2",
            "--no-uncertainty",
            "--bundle",
            s(&bundle),
        ],
        &bundle,
        "fit",
    );
    assert!(manifest["artifacts"]
        .as_array()
        .unwrap()
        .iter()
        .all(|a| a["name"] != "parameter-uncertainty"));

    let bundle = dir.join("simulate");
    let manifest = printed_manifest(
        &[
            "simulate",
            SIMPLE_MODEL,
            SIMPLE_EVENTS,
            "--seed",
            "11",
            "--replicates",
            "2",
            "--bundle",
            s(&bundle),
        ],
        &bundle,
        "simulate",
    );
    assert_eq!(manifest["status"], "success");
    let _ = fs::remove_dir_all(dir);
}

#[test]
fn an_exploration_bundle_is_partial_with_some_failed_points_and_failed_with_none_successful() {
    let dir = scratch("explore");
    let base = read_json(root().join(format!("{EXPLORE}/omega_collapse_failures.request.json")));
    let model = format!("{EXPLORE}/simple.model.json");
    let events = format!("{EXPLORE}/simple.events.json");
    // The committed request: the four most collapsed of thirteen points fail.
    // Moved wholly into the collapse: every point fails.
    let mut collapsed = base.clone();
    collapsed["axes"][0]["range"]["chart_offset"][1] = serde_json::json!(-400.0);
    collapsed["design"]["points_per_axis"] = serde_json::json!(3);
    for (label, request, status) in [("some", base, "partial"), ("all", collapsed, "failed")] {
        let request_path = dir.join(format!("{label}.request.json"));
        fs::write(&request_path, serde_json::to_vec(&request).unwrap()).unwrap();
        let bundle = dir.join(label);
        let report_path = dir.join(format!("{label}.json"));
        succeeded(&[
            "explore",
            &model,
            &events,
            s(&request_path),
            "--bundle",
            s(&bundle),
            "--output",
            s(&report_path),
        ]);
        let denominators = &read_json(&report_path)["denominators"];
        let failed = denominators["failed"].as_u64().unwrap();
        let successful = denominators["successful"].as_u64().unwrap();
        assert!(failed > 0, "{label}: {denominators}");
        assert_eq!(
            successful == 0,
            status == "failed",
            "{label}: {denominators}"
        );
        assert_eq!(read_json(bundle.join("manifest.json"))["status"], status);
    }
    let _ = fs::remove_dir_all(dir);
}

#[test]
fn occasion_and_group_occasion_diagnostics_take_the_shash_flags_as_the_toggle_they_name() {
    for (model, events) in [
        (IOV_MODEL, IOV_EVENTS),
        (GROUP_OCCASION_MODEL, GROUP_EVENTS),
    ] {
        for flag in ["--enable-shash", "--disable-shash"] {
            let output = succeeded(&["diagnostics", model, events, flag]);
            let report: Value = serde_json::from_slice(&output.stdout).unwrap();
            let kappa = report["kappa_shrinkage"]["kappa_shape"].as_array();
            let fitted = report.to_string().contains("\"shash\"");
            assert_eq!(fitted, flag == "--enable-shash", "{model} {flag}");
            if flag == "--enable-shash" {
                assert!(
                    kappa.is_some_and(|k| k.iter().all(|e| e["shash"].is_object())),
                    "{model}: {report}"
                );
            }
        }
    }
}

#[test]
fn verify_exits_with_failure_on_a_project_whose_payload_was_altered() {
    let dir = scratch("verify");
    let store = dir.join("store");
    copy_dir(&root().join(STORE_FIXTURE), &store);
    let clean = succeeded(&["project", "verify", "--project", s(&store)]);
    assert_eq!(
        serde_json::from_slice::<Value>(&clean.stdout).unwrap()["valid"],
        true
    );
    let object = first_file(&store.join("objects"));
    let mut permissions = fs::metadata(&object).unwrap().permissions();
    #[allow(clippy::permissions_set_readonly_false)]
    permissions.set_readonly(false);
    fs::set_permissions(&object, permissions).unwrap();
    fs::write(&object, b"tampered").unwrap();
    let output = mantra(&["project", "verify", "--project", s(&store)]);
    assert!(!output.status.success(), "an altered store verified");
    let report: Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(report["valid"], false);
    assert_eq!(report["counts"]["payloads_altered"], 1);
    let altered: Vec<&Value> = report["payloads"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|p| p["state"] == "altered")
        .collect();
    assert_eq!(altered.len(), 1);
    assert_eq!(altered[0]["actual_size"], 8);
    assert_eq!(
        altered[0]["digest"]["hex"],
        object.file_name().unwrap().to_str().unwrap()
    );
    let _ = fs::remove_dir_all(dir);
}

fn copy_dir(from: &Path, to: &Path) {
    fs::create_dir_all(to).unwrap();
    for entry in fs::read_dir(from).unwrap() {
        let entry = entry.unwrap();
        let target = to.join(entry.file_name());
        if entry.file_type().unwrap().is_dir() {
            copy_dir(&entry.path(), &target);
        } else {
            fs::copy(entry.path(), &target).unwrap();
        }
    }
}

fn first_file(dir: &Path) -> PathBuf {
    let mut entries: Vec<_> = fs::read_dir(dir)
        .unwrap()
        .map(|e| e.unwrap().path())
        .collect();
    entries.sort();
    let first = entries
        .into_iter()
        .next()
        .unwrap_or_else(|| panic!("no file under {}", dir.display()));
    if first.is_dir() {
        first_file(&first)
    } else {
        first
    }
}

#[test]
fn an_uncertainty_simulation_without_a_bundle_prints_the_committed_report() {
    let output = succeeded(&[
        "simulate",
        "validation/geometric_uncertainty/fixtures/positive_initial.model.json",
        "fixtures/one_compartment_oral.events.json",
        "--replicates",
        "20",
        "--seed",
        "20260901",
        "--parameter-uncertainty-report",
        "validation/simulation/reports/parameter_uncertainty_source.json",
    ]);
    // The threads a run was given are the machine's and never change a result.
    let without_threads = |mut report: Value| {
        report["simulation"]["provenance"]
            .as_object_mut()
            .unwrap()
            .remove("threads");
        report
    };
    let printed: Value = serde_json::from_slice(&output.stdout).unwrap();
    let committed = read_json(
        root().join("validation/simulation/reports/oral_simulation_parameter_uncertainty.json"),
    );
    assert_eq!(without_threads(printed), without_threads(committed));
}

#[test]
fn decode_reads_the_fit_result_s_model_in_place_of_the_package_s() {
    const HMM_MODEL: &str =
        "validation/hidden_markov_likelihoods/fixtures/seizure_chain.model.json";
    const HMM_EVENTS: &str =
        "validation/hidden_markov_likelihoods/fixtures/seizure_chain.events.json";
    let dir = scratch("decode");
    // The package with one transition logit moved, as a package and as a fit result's model.
    let mut package = read_json(root().join(HMM_MODEL));
    for parameter in package["scientific_model"]["parameters"]
        .as_array_mut()
        .unwrap()
    {
        if parameter["id"] == "T_CB" {
            parameter["value"] = serde_json::json!(0.4);
        }
    }
    let moved = dir.join("moved.model.json");
    fs::write(&moved, serde_json::to_vec(&package).unwrap()).unwrap();
    let mut fit = read_json(root().join("validation/basic/reports/simple_population_fit.json"));
    fit["model"] = package["scientific_model"].clone();
    let fit_path = dir.join("fit.json");
    fs::write(&fit_path, serde_json::to_vec(&fit).unwrap()).unwrap();

    let decode = |args: &[&str]| -> Value {
        let mut all = vec!["decode"];
        all.extend_from_slice(args);
        all.extend_from_slice(&["--seed", "5"]);
        serde_json::from_slice(&succeeded(&all).stdout).unwrap()
    };
    let original = decode(&[HMM_MODEL, HMM_EVENTS]);
    let from_fit = decode(&[HMM_MODEL, HMM_EVENTS, "--fit-result", s(&fit_path)]);
    let from_package = decode(&[s(&moved), HMM_EVENTS]);
    assert_eq!(from_fit, from_package);
    assert_ne!(from_fit, original, "the moved logit changes the decoding");
    let _ = fs::remove_dir_all(dir);
}
