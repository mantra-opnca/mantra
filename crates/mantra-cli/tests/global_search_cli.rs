//! `mantra fit --optimizer gage|cma-es|multistart --search-request` (issue #306) through the
//! binary: the bundle carries the request and the candidate archive, the archive's hash is the one
//! the estimates record, and a seed named by a project attempt is resolved from that attempt's
//! recorded estimates, checked against the digest it declares.

use serde_json::{json, Value};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

const MODEL: &str = "validation/basic/fixtures/simple_initial.model.json";
const EVENTS: &str = "validation/basic/fixtures/simple_population.events.json";

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn scratch(label: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "mantra-global-search-{label}-{}",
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

fn json_of(args: &[&str]) -> Value {
    let output = mantra(args);
    assert!(
        output.status.success(),
        "mantra {}: {}",
        args.join(" "),
        String::from_utf8_lossy(&output.stderr)
    );
    serde_json::from_slice(&output.stdout).unwrap()
}

fn request(seeded: Value) -> Value {
    json!({
        "schema_version": "mantra.global-search-request/v1alpha2",
        "algorithm": {
            "kind": "cma_es", "population": 6, "initial_step": 0.2,
            "initial_mean": "package_start", "restarts": {"kind": "none"},
            "injection": {"seeded": seeded}
        },
        "coordinates": [
            {"target": {"kind": "parameter", "id": "CL"}, "range": {"chart_offset": [-1.0, 1.0]}},
            {"target": {"kind": "parameter", "id": "V"}, "range": {"chart_offset": [-1.0, 1.0]}},
            {"target": {"kind": "parameter", "id": "Ka"}, "range": {"chart_offset": [-1.0, 1.0]}}
        ],
        "held": "package_values",
        "box_policy": {"kind": "reflect"},
        "budget": {"evaluations": 24},
        "seed": 306,
        "stops": {"sigma_tolerance": 1e-6, "flat_window": 4, "flat_resolution": 1e-6,
                  "max_consecutive_refusals": 2}
    })
}

fn write(path: &Path, value: &Value) {
    fs::write(path, serde_json::to_vec_pretty(value).unwrap()).unwrap();
}

/// The bundle carries the request as given and the archive, header first; the estimates record
/// the archive's row count and SHA-256, and every candidate the fit counted is a row.
#[test]
fn the_bundle_carries_the_request_and_the_hashed_candidate_archive() {
    let dir = scratch("bundle");
    let request_path = dir.join("search.json");
    write(&request_path, &request(json!([])));
    let bundle = dir.join("bundle");
    let manifest = json_of(&[
        "fit",
        MODEL,
        EVENTS,
        "--optimizer",
        "cma-es",
        "--search-request",
        request_path.to_str().unwrap(),
        "--no-uncertainty",
        "--bundle",
        bundle.to_str().unwrap(),
    ]);
    let kinds: Vec<&str> = manifest["artifacts"]
        .as_array()
        .unwrap()
        .iter()
        .map(|a| a["kind"].as_str().unwrap())
        .collect();
    assert!(kinds.contains(&"global_search_request") && kinds.contains(&"global_search_archive"));
    let estimates: Value =
        serde_json::from_slice(&fs::read(bundle.join("estimates.json")).unwrap()).unwrap();
    let report = &estimates["global_search"];
    assert_eq!(estimates["optimizer"], "cma-es");
    let archive = fs::read_to_string(bundle.join("search-archive.ndjson")).unwrap();
    let lines: Vec<&str> = archive.lines().collect();
    let header: Value = serde_json::from_str(lines[0]).unwrap();
    assert_eq!(
        header["stream_header"]["request_sha256"],
        report["request_sha256"]
    );
    assert_eq!(
        lines.len() - 1,
        report["archive"]["rows"].as_u64().unwrap() as usize
    );
    let archive_entry = manifest["artifacts"]
        .as_array()
        .unwrap()
        .iter()
        .find(|a| a["kind"] == "global_search_archive")
        .unwrap();
    assert_eq!(archive_entry["sha256"], report["archive"]["sha256"]);
    assert_eq!(
        fs::read(bundle.join("search-request.json")).unwrap(),
        fs::read(&request_path).unwrap()
    );
}

/// A seed named by an attempt takes that attempt's fitted values in the searched chart
/// coordinates; a wrong digest, or a missing project, is refused by name.
#[test]
fn a_seed_from_a_project_attempt_is_resolved_and_its_digest_checked() {
    let dir = scratch("attempt");
    let project = dir.join("project");
    json_of(&[
        "project",
        "init",
        project.to_str().unwrap(),
        "--name",
        "search-seeds",
    ]);
    let fitted_bundle = dir.join("fitted");
    let manifest = json_of(&[
        "fit",
        MODEL,
        EVENTS,
        "--no-uncertainty",
        "--max-iterations",
        "3",
        "--bundle",
        fitted_bundle.to_str().unwrap(),
    ]);
    let digest = manifest["artifacts"]
        .as_array()
        .unwrap()
        .iter()
        .find(|a| a["kind"] == "fit_estimates")
        .unwrap()["sha256"]
        .as_str()
        .unwrap()
        .to_string();
    let attempt = json_of(&[
        "project",
        "record-attempt",
        "--project",
        project.to_str().unwrap(),
        "--bundle",
        fitted_bundle.to_str().unwrap(),
    ]);
    let attempt_id = attempt["attempt_id"].as_str().unwrap().to_string();
    let fitted: Value =
        serde_json::from_slice(&fs::read(fitted_bundle.join("estimates.json")).unwrap()).unwrap();
    let cl = fitted["model"]["parameters"]
        .as_array()
        .unwrap()
        .iter()
        .find(|p| p["id"] == "CL")
        .unwrap()["value"]
        .as_f64()
        .unwrap();
    let seed = |sha256: &str| {
        json!([{
            "seed": {"provenance": {"kind": "attempt", "attempt": attempt_id, "sha256": sha256},
                     "values": []},
            "generations": [0], "copies": 1
        }])
    };
    let request_path = dir.join("search.json");
    write(&request_path, &request(seed(&format!("sha256:{digest}"))));
    let fit = json_of(&[
        "fit",
        MODEL,
        EVENTS,
        "--optimizer",
        "cma-es",
        "--search-request",
        request_path.to_str().unwrap(),
        "--search-project",
        project.to_str().unwrap(),
        "--no-uncertainty",
    ]);
    let seeds: Vec<&Value> = fit["global_search"]["generations"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|g| g["operators"].get("injected").is_some())
        .collect();
    assert!(!seeds.is_empty(), "the seed was injected");
    // Refusals: a digest that is not the attempt's, and no project.
    write(&request_path, &request(seed(&"0".repeat(64))));
    let output = mantra(&[
        "fit",
        MODEL,
        EVENTS,
        "--optimizer",
        "cma-es",
        "--search-request",
        request_path.to_str().unwrap(),
        "--search-project",
        project.to_str().unwrap(),
        "--no-uncertainty",
    ]);
    assert!(!output.status.success());
    assert!(String::from_utf8_lossy(&output.stderr).contains("but the attempt recorded"));
    let output = mantra(&[
        "fit",
        MODEL,
        EVENTS,
        "--optimizer",
        "cma-es",
        "--search-request",
        request_path.to_str().unwrap(),
        "--no-uncertainty",
    ]);
    assert!(!output.status.success());
    assert!(String::from_utf8_lossy(&output.stderr).contains("needs --search-project"));
    // The resolved seed is the attempt's fitted CL, in its chart.
    let bundle = dir.join("seeded");
    write(&request_path, &request(seed(&digest)));
    json_of(&[
        "fit",
        MODEL,
        EVENTS,
        "--optimizer",
        "cma-es",
        "--search-request",
        request_path.to_str().unwrap(),
        "--search-project",
        project.to_str().unwrap(),
        "--no-uncertainty",
        "--bundle",
        bundle.to_str().unwrap(),
    ]);
    let configuration: Value =
        serde_json::from_slice(&fs::read(bundle.join("configuration.json")).unwrap()).unwrap();
    let values =
        &configuration["global_search"]["algorithm"]["injection"]["seeded"][0]["seed"]["values"];
    let log_cl = values
        .as_array()
        .unwrap()
        .iter()
        .find(|v| v["target"] == json!({"kind": "parameter", "id": "CL"}))
        .unwrap()["value"]["chart"]
        .as_f64()
        .unwrap();
    let expected = mantra_api::types::math::ln(cl);
    assert!((log_cl - expected).abs() < 1e-12, "{log_cl} vs ln {cl}");
}

/// `mantra fit --optimizer multistart` reads the same request file: the package start and the
/// Sobol' points are scored, each fitted by the polish optimizer, and the result names multistart.
#[test]
fn multistart_runs_from_the_same_request_file() {
    let fit = json_of(&[
        "fit",
        MODEL,
        EVENTS,
        "--optimizer",
        "multistart",
        "--search-request",
        "crates/mantra-cli/tests/fixtures/probe_search_multistart.json",
        "--no-uncertainty",
    ]);
    assert_eq!(fit["optimizer"], "multistart");
    let report = &fit["global_search"];
    assert_eq!(report["algorithm"], "multistart");
    assert_eq!(report["totals"]["evaluated"], 3);
    assert_eq!(report["totals"]["by_origin"]["sobol_start"], 2);
    assert_eq!(report["polish"]["fits"].as_array().unwrap().len(), 3);
    assert_eq!(report["polish"]["optimizer"], "rtr");
}
