//! `mantra diagnostics` for group-only and group+occasion(+period) models (issue #81 axis 1 item
//! C, phase C-xv): both were previously rejected outright — group+occasion by a named guard in
//! `evaluate_population_occasion_aware_with_cache` (phase C-xiii), group-only by the older, blanket
//! `reject_group_level_random_effects` — and now have real, dedicated support.

use serde_json::Value;
use std::fs;
use std::path::PathBuf;
use std::process::Command;

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

const GROUP_OCCASION_MODEL: &str = "fixtures/one_compartment_iv_bolus_group_iov.model.json";
const GROUP_OCCASION_EVENTS: &str = "fixtures/one_compartment_iv_bolus_group_iov.events.json";
const GROUP_ONLY_MODEL: &str = "fixtures/one_compartment_iv_bolus_group_only.model.json";

fn write_request(name: &str, contents: &str) -> PathBuf {
    let path = std::env::temp_dir().join(format!(
        "mantra-diagnostics-group-cli-{name}-{}.json",
        std::process::id()
    ));
    fs::write(&path, contents).unwrap();
    path
}

/// Fails under: the group-only branch is wired up but produces no `kappa_group_shrinkage` (or
/// still routes through the eta-only/occasion-only path, which would silently ignore the group
/// block's own contribution to every prediction).
#[test]
fn diagnostics_runs_end_to_end_on_a_group_only_model() {
    let output = Command::new(env!("CARGO_BIN_EXE_mantra"))
        .current_dir(root())
        .args(["diagnostics", GROUP_ONLY_MODEL, GROUP_OCCASION_EVENTS])
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let result: Value = serde_json::from_slice(&output.stdout).unwrap();
    assert!(result["kappa_shrinkage"].is_null());
    let group = &result["kappa_group_shrinkage"];
    assert!(!group.is_null(), "{result}");
    assert_eq!(result["eta_level_diagnostics_computed"], true);
    let candidates: Vec<&str> = group["candidates"]
        .as_array()
        .unwrap()
        .iter()
        .map(|c| c.as_str().unwrap())
        .collect();
    assert_eq!(candidates, ["posterior_variance", "pooled", "stratified"]);
    let entries = group["kappa_group_shrinkage"].as_array().unwrap();
    assert_eq!(entries.len(), 3);
    assert!(entries
        .iter()
        .any(|e| e["candidate"] == "posterior_variance" && e["group_count"] == 2));
}

/// Fails under: the group+occasion branch produces only one tier's report (either silently
/// dropping the occasion tier's `kappa_shrinkage`, or the group tier's `kappa_group_shrinkage`),
/// or still hits the old rejection guard.
#[test]
fn diagnostics_runs_end_to_end_on_a_group_occasion_model_with_both_tiers() {
    let output = Command::new(env!("CARGO_BIN_EXE_mantra"))
        .current_dir(root())
        .args(["diagnostics", GROUP_OCCASION_MODEL, GROUP_OCCASION_EVENTS])
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let result: Value = serde_json::from_slice(&output.stdout).unwrap();
    let occasion = &result["kappa_shrinkage"];
    assert!(!occasion.is_null(), "{result}");
    assert!(
        !occasion["kappa_shrinkage"].as_array().unwrap().is_empty(),
        "{result}"
    );
    let group = &result["kappa_group_shrinkage"];
    assert!(!group.is_null(), "{result}");
    assert!(
        group["kappa_group_shrinkage"]
            .as_array()
            .unwrap()
            .iter()
            .any(|e| e["candidate"] == "posterior_variance" && e["name"] == "KAPPA_SITE"),
        "{result}"
    );
    assert_eq!(result["eta_level_diagnostics_computed"], true);
}

/// Fails under: `GroupKappaShrinkageCandidate::PerIndex` is silently accepted (fabricating a
/// per-subject-ordinal bucketing that has no group-tier meaning) instead of rejected explicitly.
#[test]
fn diagnostics_rejects_per_index_for_the_group_tier() {
    let request = write_request(
        "per-index",
        r#"{"schema_version": "mantra.group-diagnostics-request/v1alpha1", "candidates": ["per_index"]}"#,
    );
    let output = Command::new(env!("CARGO_BIN_EXE_mantra"))
        .current_dir(root())
        .args(["diagnostics", GROUP_ONLY_MODEL, GROUP_OCCASION_EVENTS])
        .arg("--group-diagnostics-request")
        .arg(&request)
        .output()
        .unwrap();
    assert!(!output.status.success());
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(stderr.contains("PerIndex"), "{stderr}");
    let _ = fs::remove_file(&request);
}

/// Fails under: `KappaShrinkageCandidate::GeometryFirst` on the occasion tier of a group+occasion
/// request either errors (the old, now-superseded behavior) or silently calls the group-oblivious
/// data Fisher-information pass instead of the group-aware override (issue #81 axis 1).
#[test]
fn diagnostics_computes_occasion_geometry_first_for_a_group_occasion_model_when_requested() {
    let request = write_request(
        "geometry-first",
        r#"{"schema_version": "mantra.group-occasion-diagnostics-request/v1alpha1", "occasion_candidates": ["geometry_first"], "group_candidates": ["pooled"]}"#,
    );
    let output = Command::new(env!("CARGO_BIN_EXE_mantra"))
        .current_dir(root())
        .args(["diagnostics", GROUP_OCCASION_MODEL, GROUP_OCCASION_EVENTS])
        .arg("--group-occasion-diagnostics-request")
        .arg(&request)
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let result: Value = serde_json::from_slice(&output.stdout).unwrap();
    let occasion = &result["kappa_shrinkage"];
    let geometry_entry = occasion["kappa_shrinkage"]
        .as_array()
        .unwrap()
        .iter()
        .find(|e| e["candidate"] == "geometry_first")
        .expect("geometry_first entry present");
    assert!(geometry_entry["estimated_count"].as_u64().unwrap() > 0);
    assert!(
        geometry_entry["estimated_median_information_distance"]
            .as_f64()
            .unwrap()
            > 0.0
    );
    let _ = fs::remove_file(&request);
}

/// Fails under: `GroupKappaShrinkageCandidate::GeometryFirst` is wired up but produces no
/// `information_distance`, or errors, when explicitly requested on a group-only model.
#[test]
fn diagnostics_computes_geometry_first_for_the_group_tier_when_requested() {
    let request = write_request(
        "geometry-first-group",
        r#"{"schema_version": "mantra.group-diagnostics-request/v1alpha1", "candidates": ["posterior_variance", "geometry_first"], "include_group_detail": true}"#,
    );
    let output = Command::new(env!("CARGO_BIN_EXE_mantra"))
        .current_dir(root())
        .args(["diagnostics", GROUP_ONLY_MODEL, GROUP_OCCASION_EVENTS])
        .arg("--group-diagnostics-request")
        .arg(&request)
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let result: Value = serde_json::from_slice(&output.stdout).unwrap();
    let group = &result["kappa_group_shrinkage"];
    let geometry_entry = group["kappa_group_shrinkage"]
        .as_array()
        .unwrap()
        .iter()
        .find(|e| e["candidate"] == "geometry_first")
        .expect("geometry_first entry present");
    assert_eq!(geometry_entry["group_count"], 2);
    assert!(
        geometry_entry["median_information_distance"]
            .as_f64()
            .unwrap()
            > 0.0
    );
    let groups = group["groups"].as_array().unwrap();
    assert_eq!(groups.len(), 2);
    assert!(groups
        .iter()
        .all(|g| g["information_distance"].as_f64().unwrap() > 0.0));
    let _ = fs::remove_file(&request);
}

/// Fails under: `GroupKappaShrinkageCandidate::PerGroup` is wired up but produces no per-group
/// breakdown, or its values are pooled/averaged rather than reported individually per group, when
/// explicitly requested on a group-only model (issue #81 axis 1, `PerGroup` item).
#[test]
fn diagnostics_computes_per_group_kappa_shrinkage_when_requested() {
    let request = write_request(
        "per-group",
        r#"{"schema_version": "mantra.group-diagnostics-request/v1alpha1", "candidates": ["posterior_variance", "per_group"]}"#,
    );
    let output = Command::new(env!("CARGO_BIN_EXE_mantra"))
        .current_dir(root())
        .args(["diagnostics", GROUP_ONLY_MODEL, GROUP_OCCASION_EVENTS])
        .arg("--group-diagnostics-request")
        .arg(&request)
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let result: Value = serde_json::from_slice(&output.stdout).unwrap();
    let group = &result["kappa_group_shrinkage"];
    let per_group_entry = group["kappa_group_shrinkage"]
        .as_array()
        .unwrap()
        .iter()
        .find(|e| e["candidate"] == "per_group")
        .expect("per_group entry present");
    let groups = per_group_entry["groups"].as_array().unwrap();
    assert_eq!(groups.len(), 2);
    for entry in groups {
        assert!(entry["group_label"].is_string());
        assert!(entry["sd_shrinkage_percent"].is_number());
        assert!(entry["var_shrinkage_percent"].is_number());
    }
    let _ = fs::remove_file(&request);
}

/// Fails under: `GroupKappaShrinkageCandidate::PerGroup` is not usable in the combined
/// group+occasion request's `group_candidates`, even though it needs no occasion-tier interaction.
#[test]
fn diagnostics_computes_per_group_kappa_shrinkage_on_a_group_occasion_model() {
    let request = write_request(
        "per-group-combined",
        r#"{"schema_version": "mantra.group-occasion-diagnostics-request/v1alpha1", "occasion_candidates": ["pooled"], "group_candidates": ["per_group"]}"#,
    );
    let output = Command::new(env!("CARGO_BIN_EXE_mantra"))
        .current_dir(root())
        .args(["diagnostics", GROUP_OCCASION_MODEL, GROUP_OCCASION_EVENTS])
        .arg("--group-occasion-diagnostics-request")
        .arg(&request)
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let result: Value = serde_json::from_slice(&output.stdout).unwrap();
    let group = &result["kappa_group_shrinkage"];
    let per_group_entry = group["kappa_group_shrinkage"]
        .as_array()
        .unwrap()
        .iter()
        .find(|e| e["candidate"] == "per_group")
        .expect("per_group entry present");
    assert!(!per_group_entry["groups"].as_array().unwrap().is_empty());
    let _ = fs::remove_file(&request);
}

/// Sites in studies beside an occasion block (issue #512): each command that reads the structure
/// runs, and the one document with no place for a group inside a group refuses by name. Fails
/// under: a tier left out of the diagnostics, or reported under the one-tier section.
#[test]
fn nested_groups_beside_occasions_run_and_are_reported_by_tier() {
    let read = |path: &str| -> Value {
        serde_json::from_slice(&fs::read(root().join(path)).unwrap()).unwrap()
    };
    let mut model = read(GROUP_OCCASION_MODEL);
    let science = &mut model["scientific_model"];
    let blocks = science["random_effects"].as_array_mut().unwrap();
    let site = blocks.iter_mut().find(|b| b["id"] == "IOG").unwrap();
    site["level"]["group"]["parent"] = "STUDY".into();
    blocks.push(serde_json::json!({
        "id": "IOT", "effects": ["KAPPA_STUDY"], "covariance": [[0.05]],
        "level": {"group": {"covariate": "STUDY"}}
    }));
    let exponent = &mut science["individual_parameters"][0]["expression"]["args"][1]["arg"];
    *exponent = serde_json::json!({"op": "add", "args": [
        exponent.clone(), {"op": "random_effect", "id": "KAPPA_STUDY"}]});
    let mut events = read(GROUP_OCCASION_EVENTS);
    events["covariates"]
        .as_array_mut()
        .unwrap()
        .push(serde_json::json!({
            "id": "STUDY", "value": {"type": "categorical", "levels": ["T"]},
            "missingness": {"policy": "forbidden"}
        }));
    let records = events["records"].as_array_mut().unwrap();
    let studies: Vec<Value> = (records.iter())
        .filter(|r| r["covariate"] == "SITE")
        .map(|r| {
            let mut record = r.clone();
            record["covariate"] = "STUDY".into();
            record["value"] = "T".into();
            record["source_row"] = 100.into();
            record
        })
        .collect();
    records.extend(studies);
    let dir = std::env::temp_dir().join(format!("mantra-nested-cli-{}", std::process::id()));
    fs::create_dir_all(&dir).unwrap();
    let (model_path, events_path) = (dir.join("model.json"), dir.join("events.json"));
    fs::write(&model_path, serde_json::to_vec(&model).unwrap()).unwrap();
    fs::write(&events_path, serde_json::to_vec(&events).unwrap()).unwrap();
    let run = |command: &[&str]| {
        Command::new(env!("CARGO_BIN_EXE_mantra"))
            .current_dir(root())
            .arg(command[0])
            .args([&model_path, &events_path])
            .args(&command[1..])
            .output()
            .unwrap()
    };
    let output = |command: &[&str]| -> Value {
        let done = run(command);
        assert!(
            done.status.success(),
            "{command:?}: {}",
            String::from_utf8_lossy(&done.stderr)
        );
        serde_json::from_slice(&done.stdout).unwrap()
    };
    let report = output(&["diagnostics"]);
    let tiers: Vec<&Value> = (report["group_tier_shrinkage"].as_array().unwrap().iter())
        .map(|tier| &tier["covariate"])
        .collect();
    assert_eq!(tiers.len(), 2, "{tiers:?}");
    assert!(tiers.iter().any(|t| **t == "SITE") && tiers.iter().any(|t| **t == "STUDY"));
    assert!(report["kappa_group_shrinkage"].is_null());
    assert!(!report["kappa_shrinkage"].is_null());
    output(&["simulate", "--with-variability", "--replicates", "2"]);
    let fit = output(&["fit", "--max-iterations", "2", "--no-uncertainty"]);
    assert_eq!(fit["latent_structure"], "group_occasion");
    for kind in [
        "fixed_effect_conditional_gauss_newton_latent_modes",
        "variance_component_expected_information_log_cholesky",
    ] {
        output(&["information", "--kind", kind]);
    }
    let refused = run(&["evaluate-population"]);
    assert!(!refused.status.success());
    let message = String::from_utf8_lossy(&refused.stderr).into_owned();
    assert!(message.contains("more than one tier"), "{message}");
    let _ = fs::remove_dir_all(&dir);
}
