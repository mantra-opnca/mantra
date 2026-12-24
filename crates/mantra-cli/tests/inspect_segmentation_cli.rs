//! `mantra inspect-segmentation` (issue #293): the segmented analysis of an inferred occasion
//! process at the model's parameters, its candidates echoed, its posterior summaries consistent,
//! and a subject past the request's cap refused by name.

use std::path::PathBuf;
use std::process::Command;

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

const MODEL: &str = "fixtures/one_compartment_oral_segmented_iov.model.json";
const EVENTS: &str = "fixtures/one_compartment_oral_iov.events.json";
const REQUEST: &str = "fixtures/one_compartment_oral_segmented_iov.segmentation-request.json";

fn run(arguments: &[&str]) -> std::process::Output {
    Command::new(env!("CARGO_BIN_EXE_mantra"))
        .current_dir(root())
        .args(arguments)
        .output()
        .unwrap()
}

#[test]
fn the_report_echoes_candidates_and_its_posteriors_are_consistent() {
    let output = run(&[
        "inspect-segmentation",
        MODEL,
        EVENTS,
        "--segmentation-request",
        REQUEST,
    ]);
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let report: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(
        report["schema_version"],
        "mantra.segmentation-report/v1alpha1"
    );
    assert_eq!(report["objective"], "SegmentedIovMixtureLaplace");
    assert_eq!(report["boundary_support"], "compiled_record_cuts");
    let mixture = report["mixture_objective"].as_f64().unwrap();
    let profile = report["profile_objective"].as_f64().unwrap();
    assert!(profile >= mixture);
    for subject in report["subjects"].as_array().unwrap() {
        let posterior: f64 = subject["posterior_by_count"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_f64().unwrap())
            .sum();
        assert!((posterior - 1.0).abs() < 1e-12, "{subject}");
        let prior: f64 = subject["prior_by_count"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_f64().unwrap())
            .sum();
        assert!((prior - 1.0).abs() < 1e-12, "{subject}");
        assert!(subject["profile_gap"].as_f64().unwrap() >= 0.0);
        assert_eq!(
            subject["inclusion"].as_array().unwrap().len(),
            subject["candidates"].as_array().unwrap().len()
        );
        let top = subject["top"].as_array().unwrap();
        assert!(!top.is_empty() && top.len() <= 5);
        assert_eq!(top[0]["cuts"], subject["map"]["cuts"]);
    }
}

#[test]
fn a_subject_past_the_cap_and_a_model_without_the_block_are_refused() {
    let directory =
        std::env::temp_dir().join(format!("inspect-segmentation-{}", std::process::id()));
    std::fs::create_dir_all(&directory).unwrap();
    let mut request: serde_json::Value =
        serde_json::from_slice(&std::fs::read(root().join(REQUEST)).unwrap()).unwrap();
    request["support"]["max_configurations"] = serde_json::json!(3);
    let capped = directory.join("capped.json");
    std::fs::write(&capped, serde_json::to_vec(&request).unwrap()).unwrap();
    let output = run(&[
        "inspect-segmentation",
        MODEL,
        EVENTS,
        "--segmentation-request",
        capped.to_str().unwrap(),
    ]);
    assert!(!output.status.success());
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(stderr.contains("max_configurations of 3"), "{stderr}");
    let output = run(&[
        "inspect-segmentation",
        "fixtures/one_compartment_oral_iov_formulation.model.json",
        EVENTS,
        "--segmentation-request",
        REQUEST,
    ]);
    assert!(!output.status.success());
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(stderr.contains("inferred_occasion"), "{stderr}");
    let _ = std::fs::remove_dir_all(&directory);
}

/// A segmented fit whose clearance reads a time-varying covariate: the fit and its uncertainty
/// report bind the covariate to the population's series alike (issue #293; the report once
/// recompiled the fitted package without the binding and lost its uncertainty).
#[test]
fn a_segmented_fit_reading_a_series_covariate_reports_its_uncertainty() {
    let fit = series_covariate_fit(
        "fixed",
        serde_json::json!({"kind": "fixed", "probabilities": [0.5, 0.5]}),
    );
    assert!(coordinates(&fit).iter().any(|c| c == "THETA"));
}

fn coordinates(fit: &serde_json::Value) -> Vec<String> {
    serde_json::from_value(fit["uncertainty"]["coordinates"].clone()).unwrap()
}

/// A fitted count law (issue #458) moves off its start and the fit keeps its uncertainty report,
/// inside the simplex and on a face; the report's coordinates are those of the law's support.
/// Fails under: the fitted law compared with the source's as if it were structure.
#[test]
fn a_fitted_count_law_keeps_the_uncertainty_report_inside_the_simplex_and_on_a_face() {
    let law = serde_json::json!({"kind": "truncated_categorical", "initial": [0.6, 0.4]});
    let inside = series_covariate_fit("fitted-law", law);
    let probabilities: Vec<f64> =
        serde_json::from_value(inside["report"]["count_probabilities"].clone()).unwrap();
    assert!(
        probabilities.iter().all(|p| *p > 0.01) && (probabilities[0] - 0.6).abs() > 1e-3,
        "{probabilities:?}"
    );
    let fixed = series_covariate_fit(
        "fixed-law",
        serde_json::json!({"kind": "fixed", "probabilities": [0.5, 0.5]}),
    );
    // One coordinate for the two counts' law.
    assert_eq!(coordinates(&inside).len(), coordinates(&fixed).len() + 1);

    // Three subjects whose three counts end on a vertex.
    let dir = std::env::temp_dir().join(format!("mantra-segmented-face-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let fixtures = root().join("validation/segmented_iov/fixtures");
    let mut model: serde_json::Value =
        serde_json::from_slice(&std::fs::read(fixtures.join("iv.model.json")).unwrap()).unwrap();
    model["scientific_model"]["random_effects"][1]["level"]["inferred_occasion"]["count_law"] =
        serde_json::json!({"kind": "truncated_categorical", "initial": [0.5, 0.3, 0.2]});
    let model_path = dir.join("model.json");
    std::fs::write(&model_path, serde_json::to_vec(&model).unwrap()).unwrap();
    let output = run(&[
        "fit",
        model_path.to_str().unwrap(),
        "validation/segmented_iov/fixtures/iv.events.json",
        "--segmentation-request",
        "validation/segmented_iov/fixtures/iv.segmentation-request.json",
    ]);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(output.status.success(), "{stderr}");
    let face: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(face["converged"], true);
    assert!(
        face["uncertainty_unavailable"].is_null(),
        "{}",
        face["uncertainty_unavailable"]
    );
    let law: Vec<f64> =
        serde_json::from_value(face["report"]["count_probabilities"].clone()).unwrap();
    assert!(law.contains(&0.0), "{law:?}");
    let support = law.iter().filter(|p| **p > 0.0).count();
    let law_coordinates = coordinates(&face)
        .iter()
        .filter(|c| c.starts_with("segment_count_log_ratio"))
        .count();
    assert_eq!(law_coordinates, support - 1, "{:?}", coordinates(&face));
    let _ = std::fs::remove_dir_all(&dir);
}

/// The fit of the series-covariate study under one count law.
fn series_covariate_fit(name: &str, count_law: serde_json::Value) -> serde_json::Value {
    let dir = std::env::temp_dir().join(format!(
        "mantra-segmented-series-{name}-{}",
        std::process::id()
    ));
    std::fs::create_dir_all(&dir).unwrap();
    let model = serde_json::json!({
        "schema_version": "mantra.model-package/v1alpha5",
        "scientific_model": {
            "id": "segmented-series-covariate",
            "parameters": [
                {"id": "CL", "value": 4.0, "unit": {"symbol": "L/h"}, "domain": "positive", "role": "structural"},
                {"id": "V", "value": 20.0, "unit": {"symbol": "L"}, "domain": "positive", "role": "structural"},
                {"id": "THETA", "value": 0.5, "unit": {"symbol": "1"}, "domain": "real", "role": "structural"},
                {"id": "SIGMA_ADD", "value": 0.3, "unit": {"symbol": "mg/L"}, "domain": "nonnegative", "role": "residual"}
            ],
            "random_effects": [
                {"id": "IIV", "effects": ["ETA_CL"], "covariance": [[0.09]]},
                {"id": "IOV", "effects": ["KAPPA_CL"], "covariance": [[0.09]], "level": {"inferred_occasion": {
                    "max_breakpoints": 1,
                    "count_law": count_law,
                    "location_law": {"kind": "uniform_over_admissible_cut_sets"},
                    "inadmissible_count": "error"
                }}}
            ],
            "individual_parameters": [
                {"id": "CL_i", "unit": {"symbol": "L/h"}, "expression": {"op": "multiply", "args": [
                    {"op": "fixed", "id": "CL"},
                    {"op": "pow", "base": {"op": "covariate", "id": "RFN"}, "exponent": {"op": "fixed", "id": "THETA"}},
                    {"op": "exp", "arg": {"op": "add", "args": [
                        {"op": "random_effect", "id": "ETA_CL"},
                        {"op": "random_effect", "id": "KAPPA_CL"}
                    ]}}
                ]}},
                {"id": "V_i", "unit": {"symbol": "L"}, "expression": {"op": "fixed", "id": "V"}}
            ],
            "components": [{"kind": "one_compartment_linear", "id": "PK", "clearance": "CL_i",
                            "volume": "V_i", "routes": {"iv": {}}}],
            "endpoints": [{"id": "DV", "component": "PK", "prediction": "central_concentration",
                           "likelihood": {"kind": "additive_normal", "sigma_add": "SIGMA_ADD"}}]
        },
        "data_bindings": [],
        "capability_requirements": [],
        "extensions": {}
    });
    let mut records = Vec::new();
    let mut row = 0;
    let noise = [0.21, -0.13, 0.05, -0.27, 0.18, -0.04, 0.11, -0.2, 0.08];
    for subject in 0..8 {
        let id = format!("s{subject}");
        let eta: f64 = [-0.2, 0.1, 0.25, -0.1, 0.0, 0.15, -0.25, 0.05][subject];
        let renal: [f64; 2] = [1.0, 0.7 + 0.1 * subject as f64];
        let shift = if subject % 2 == 0 { 0.5 } else { 0.0 };
        let mut amount: f64 = 0.0;
        let mut last = 0.0;
        for (d, dose) in [0.0, 24.0].into_iter().enumerate() {
            let k = 4.0
                * mantra_types::math::powf(renal[d], 0.5)
                * mantra_types::math::exp(eta + if d == 1 { shift } else { 0.0 })
                / 20.0;
            records.push(
                serde_json::json!({"subject": id, "time": dose, "order": -1, "source_row": row,
                "kind": "series_event", "series": "RFN", "value": renal[d]}),
            );
            row += 1;
            let previous =
                4.0 * mantra_types::math::powf(renal[0], 0.5) * mantra_types::math::exp(eta) / 20.0;
            amount = amount * mantra_types::math::exp(-(dose - last) * previous) + 100.0;
            last = dose;
            records.push(
                serde_json::json!({"subject": id, "time": dose, "order": 0, "source_row": row,
                "kind": "dose", "administration": "iv", "amount": 100.0}),
            );
            row += 1;
            for dt in [1.0, 4.0, 12.0] {
                let value =
                    amount / 20.0 * mantra_types::math::exp(-k * dt) + noise[row % noise.len()];
                records.push(
                    serde_json::json!({"subject": id, "time": dose + dt, "order": 1,
                    "source_row": row, "kind": "observation", "value": value}),
                );
                row += 1;
            }
        }
    }
    let events = serde_json::json!({
        "schema_version": "mantra.events/v1alpha5",
        "units": {"time": "h", "amount": "mg", "concentration": "mg/L"},
        "series": [{"id": "RFN", "value": {"type": "numeric", "unit": "1", "lower": 0.0},
                    "missingness": {"policy": "forbidden"}}],
        "records": records
    });
    let request = serde_json::json!({
        "schema_version": "mantra.segmentation-request/v1alpha1",
        "support": {"candidates": {"kind": "before_records", "kinds": ["dose"]},
                    "min_records_per_segment": 2, "min_included_observations_per_segment": 1,
                    "max_configurations": 10},
        "analysis": {"kind": "mixture"}
    });
    let path = |name: &str| dir.join(name).to_str().unwrap().to_string();
    for (name, document) in [
        ("model.json", &model),
        ("events.json", &events),
        ("request.json", &request),
    ] {
        std::fs::write(dir.join(name), serde_json::to_vec(document).unwrap()).unwrap();
    }
    let output = run(&[
        "fit",
        &path("model.json"),
        &path("events.json"),
        "--segmentation-request",
        &path("request.json"),
        "--output",
        &path("fit.json"),
    ]);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(output.status.success(), "{stderr}");
    assert!(!stderr.contains("uncertainty is unavailable"), "{stderr}");
    let fit: serde_json::Value =
        serde_json::from_slice(&std::fs::read(dir.join("fit.json")).unwrap()).unwrap();
    assert!(
        fit["uncertainty_unavailable"].is_null(),
        "{}",
        fit["uncertainty_unavailable"]
    );
    std::fs::remove_dir_all(&dir).ok();
    fit
}

/// Stage 3 (`--ordered-time`, issue #293): every count of every subject is reported with its
/// seeds, and the flag excludes a Stage 1 request.
#[test]
fn the_ordered_time_report_lists_every_count_and_excludes_a_stage_one_request() {
    let dir = std::env::temp_dir().join(format!("mantra-ordered-time-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let request = dir.join("ordered-time.json");
    std::fs::write(
        &request,
        br#"{"window_start": "state_start", "min_separation": 1.0}"#,
    )
    .unwrap();
    let model = "validation/segmented_iov/fixtures/michaelis_menten.model.json";
    let events = "validation/segmented_iov/fixtures/michaelis_menten.events.json";
    let output = run(&[
        "inspect-segmentation",
        model,
        events,
        "--ordered-time",
        request.to_str().unwrap(),
    ]);
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let report: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(report["objective"], "SegmentedIovOrderedTimeLaplace");
    for subject in report["subjects"].as_array().unwrap() {
        let counts = subject["counts"].as_array().unwrap();
        assert_eq!(
            counts.len() as u64,
            report["max_breakpoints"].as_u64().unwrap() + 1
        );
        assert_eq!(counts[0]["seeds"], 1);
        let posterior: f64 = subject["posterior_by_count"]
            .as_array()
            .unwrap()
            .iter()
            .map(|p| p.as_f64().unwrap())
            .sum();
        assert!((posterior - 1.0).abs() < 1e-12);
    }
    let output = run(&[
        "inspect-segmentation",
        model,
        events,
        "--ordered-time",
        request.to_str().unwrap(),
        "--segmentation-request",
        "validation/segmented_iov/fixtures/michaelis_menten.segmentation-request.json",
    ]);
    assert!(!output.status.success());
    std::fs::remove_dir_all(&dir).ok();
}
