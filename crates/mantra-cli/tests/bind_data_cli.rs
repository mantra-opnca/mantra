use serde_json::{json, Value};
use std::fs;
use std::path::PathBuf;
use std::process::Command;

fn temporary_directory(label: &str) -> PathBuf {
    let path = std::env::temp_dir().join(format!(
        "mantra-{label}-{}-{}",
        std::process::id(),
        std::thread::current().name().unwrap_or("test")
    ));
    let _ = fs::remove_dir_all(&path);
    fs::create_dir_all(&path).unwrap();
    path
}

#[test]
fn bind_data_writes_events_and_versioned_report() {
    let directory = temporary_directory("bind-success");
    let events = directory.join("events.json");
    let report = directory.join("report.json");
    let status = Command::new(env!("CARGO_BIN_EXE_mantra"))
        .args([
            "bind-data",
            "../../fixtures/one_compartment_oral.csv",
            "--binding",
            "../../fixtures/one_compartment_oral.binding.json",
            "--output",
            events.to_str().unwrap(),
            "--report-output",
            report.to_str().unwrap(),
        ])
        .current_dir(env!("CARGO_MANIFEST_DIR"))
        .status()
        .unwrap();
    assert!(status.success());
    let events: Value = serde_json::from_slice(&fs::read(events).unwrap()).unwrap();
    let report: Value = serde_json::from_slice(&fs::read(report).unwrap()).unwrap();
    assert_eq!(events["schema_version"], "mantra.events/v1alpha5");
    assert_eq!(
        report["schema_version"],
        "mantra.data-binding-report/v1alpha2"
    );
    assert_eq!(report["status"], "success");
}

#[test]
fn failed_bind_data_writes_report_without_event_output() {
    let directory = temporary_directory("bind-failure");
    let source = directory.join("bad.csv");
    let events = directory.join("events.json");
    let report = directory.join("report.json");
    fs::write(
        &source,
        "ID,TIME,EVID,AMT,DV,MDV,CENS,LLOQ,ORDER\ns1,0,99,,1,0,0,,\n",
    )
    .unwrap();
    let status = Command::new(env!("CARGO_BIN_EXE_mantra"))
        .args([
            "bind-data",
            source.to_str().unwrap(),
            "--binding",
            "../../fixtures/one_compartment_oral.binding.json",
            "--output",
            events.to_str().unwrap(),
            "--report-output",
            report.to_str().unwrap(),
        ])
        .current_dir(env!("CARGO_MANIFEST_DIR"))
        .status()
        .unwrap();
    assert!(!status.success());
    assert!(!events.exists());
    let report: Value = serde_json::from_slice(&fs::read(report).unwrap()).unwrap();
    assert_eq!(report["status"], "failed");
    assert_eq!(report["canonical_record_count"], 0);
}

const LN_2PI_HALF: f64 = 0.918_938_533_204_672_7;

/// The oral fixture with two effects and no residual parameter: each record is normal at its own declared SD.
fn known_sd_model() -> Value {
    let mut model: Value = serde_json::from_slice(
        &fs::read(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../fixtures/one_compartment_oral.model.json"
        ))
        .unwrap(),
    )
    .unwrap();
    let science = &mut model["scientific_model"];
    science["parameters"]
        .as_array_mut()
        .unwrap()
        .retain(|parameter| parameter["role"] == "structural");
    // Four subjects estimate at most four covariance coordinates: no effect on absorption.
    science["random_effects"][0] = json!({"id": "IIV", "effects": ["ETA_CL", "ETA_V"],
        "covariance": [[0.09, 0.01], [0.01, 0.09]]});
    science["individual_parameters"][2]["expression"] = json!({"op": "fixed", "id": "Ka"});
    let sd = json!({"op": "record_value", "id": "sd"});
    let z = json!({"op": "divide",
        "numerator": {"op": "subtract", "left": {"op": "observation"}, "right": {"op": "prediction"}},
        "denominator": sd});
    science["endpoints"][0]["likelihood"] = json!({
        "kind": "custom", "parameters": [], "support": "continuous",
        "observed_nll": {"op": "add", "args": [
            {"op": "multiply", "args": [{"op": "constant", "value": 0.5}, z.clone(), z]},
            {"op": "log", "arg": sd},
            {"op": "constant", "value": LN_2PI_HALF}
        ]},
        "fisher_weight": {"op": "divide", "numerator": {"op": "constant", "value": 1.0},
            "denominator": {"op": "multiply", "args": [sd, sd]}}
    });
    model
}

/// Issue #416, end to end: a fit of events bound from a CSV with an SD column is the fit of the
/// events with the same SDs written on their records by hand, bit for bit. The SDs differ from
/// record to record, and scaling them moves the objective, so a value read from another record,
/// left out or left in its source unit would show.
#[test]
fn a_fit_reads_the_standard_deviations_a_csv_column_declares() {
    let directory = temporary_directory("bind-record-values");
    let declaration = json!({
        "id": "sd", "value": {"type": "numeric", "unit": "mg/L", "lower": 0.0},
        "missingness": {"policy": "forbidden"}
    });
    let write = |name: &str, bytes: &[u8]| {
        let path = directory.join(name);
        fs::write(&path, bytes).unwrap();
        path.to_str().unwrap().to_owned()
    };
    let mut plain: Value = serde_json::from_slice(
        &fs::read(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../fixtures/one_compartment_oral.binding.json"
        ))
        .unwrap(),
    )
    .unwrap();
    let concentrations = [
        [1.86, 2.75, 3.17, 2.48, 1.17],
        [2.10, 3.05, 3.31, 2.61, 1.21],
        [1.55, 2.41, 2.95, 2.60, 1.44],
        [2.31, 3.22, 3.40, 2.35, 0.92],
    ];
    // The SD column is in ug/L, the declared value in mg/L.
    let source_sd = |subject: usize, record: usize, scale: f64| {
        scale * (100 + 25 * subject + 40 * record) as f64
    };
    let csv = |scale: Option<f64>| {
        let mut text = String::from("ID,TIME,EVID,AMT,DV,MDV,CENS,LLOQ,ORDER");
        text.push_str(if scale.is_some() { ",SD\n" } else { "\n" });
        for (subject, values) in concentrations.iter().enumerate() {
            let cell = |sd: Option<f64>| match (scale, sd) {
                (None, _) => String::new(),
                (Some(_), None) => ",".into(),
                (Some(scale), Some(sd)) => format!(",{}", sd * scale),
            };
            text.push_str(&format!("s{subject},0,1,100,,1,0,,0{}\n", cell(None)));
            for (record, (time, value)) in [0.5, 1.0, 2.0, 4.0, 8.0].iter().zip(values).enumerate()
            {
                let sd = source_sd(subject, record, 1.0);
                text.push_str(&format!(
                    "s{subject},{time},0,,{value},0,0,,{}\n",
                    cell(Some(sd))
                ));
            }
        }
        text
    };
    let run = |args: &[&str]| {
        let output = Command::new(env!("CARGO_BIN_EXE_mantra"))
            .args(args)
            .output()
            .unwrap();
        assert!(
            output.status.success(),
            "{args:?}: {}",
            String::from_utf8_lossy(&output.stderr)
        );
    };
    let bind = |name: &str, profile: &Value, csv: &str| {
        let events = directory.join(format!("{name}.events.json"));
        run(&[
            "bind-data",
            &write(&format!("{name}.csv"), csv.as_bytes()),
            "--binding",
            &write(
                &format!("{name}.binding.json"),
                &serde_json::to_vec(profile).unwrap(),
            ),
            "--output",
            events.to_str().unwrap(),
        ]);
        serde_json::from_slice::<Value>(&fs::read(events).unwrap()).unwrap()
    };
    let model = write(
        "model.json",
        &serde_json::to_vec(&known_sd_model()).unwrap(),
    );
    let fit = |name: &str, events: &Value| {
        let fitted = directory.join(format!("{name}.fit.json"));
        run(&[
            "fit",
            &model,
            &write(
                &format!("{name}.fit-events.json"),
                &serde_json::to_vec(events).unwrap(),
            ),
            "--max-iterations",
            "4",
            "--no-uncertainty",
            "--output",
            fitted.to_str().unwrap(),
        ]);
        let fitted: Value = serde_json::from_slice(&fs::read(fitted).unwrap()).unwrap();
        (
            fitted["objective"].as_f64().expect("an objective"),
            fitted["model"].clone(),
        )
    };

    let mut by_hand = bind("plain", &plain, &csv(None));
    by_hand["record_values"] = json!([declaration]);
    let mut next = vec![0; concentrations.len()];
    for record in by_hand["records"].as_array_mut().unwrap() {
        if record["kind"] == "observation" {
            let subject: usize = record["subject"].as_str().unwrap()[1..].parse().unwrap();
            let sd = source_sd(subject, next[subject], 1.0) * 0.001;
            record["record_values"] = json!({"sd": sd});
            next[subject] += 1;
        }
    }
    plain["record_value_columns"] = json!([{
        "column": "SD", "declaration": declaration,
        "unit_conversion": {"source_unit": "ug/L", "canonical_unit": "mg/L", "factor": 0.001}
    }]);
    let bound = bind("bound", &plain, &csv(Some(1.0)));
    assert_eq!(bound["records"], by_hand["records"]);
    let (objective, estimates) = fit("bound", &bound);
    assert_eq!((objective, estimates), fit("by-hand", &by_hand));
    let (wider, _) = fit("wider", &bind("wider", &plain, &csv(Some(2.0))));
    assert!((wider - objective).abs() > 1.0, "{wider} {objective}");
}

const ADPPK: &str = "../../validation/adppk_binding/fixtures";

fn mantra(args: &[&str]) -> std::process::Output {
    Command::new(env!("CARGO_BIN_EXE_mantra"))
        .args(args)
        .current_dir(env!("CARGO_MANIFEST_DIR"))
        .output()
        .unwrap()
}

fn json_at(path: &std::path::Path) -> Value {
    serde_json::from_slice(&fs::read(path).unwrap()).unwrap()
}

/// Issue #428: every artifact of an import is written, linked by digest, and the resolved profile
/// binds the normalized table to the same bytes with the ordinary command.
#[test]
fn an_adppk_import_writes_its_artifacts_and_replays_through_the_ordinary_binding() {
    let directory = temporary_directory("adppk-success");
    let path = |name: &str| directory.join(name).to_str().unwrap().to_owned();
    let (source, request) = (
        format!("{ADPPK}/pooled.adppk.csv"),
        format!("{ADPPK}/pooled.request.json"),
    );
    let imported = mantra(&[
        "bind-data",
        &source,
        "--adppk-request",
        &request,
        "--output",
        &path("events.json"),
        "--report-output",
        &path("binding-report.json"),
        "--provenance-output",
        &path("import-report.json"),
        "--resolved-binding-output",
        &path("binding.json"),
        "--normalized-output",
        &path("normalized.csv"),
    ]);
    assert!(
        imported.status.success(),
        "{}",
        String::from_utf8_lossy(&imported.stderr)
    );
    let report = json_at(&directory.join("import-report.json"));
    let binding = json_at(&directory.join("binding-report.json"));
    assert_eq!(
        report["schema_version"],
        "mantra.adppk-import-report/v1alpha1"
    );
    assert_eq!(report["assessment"]["adam_conformance"], "not_evaluated");
    assert_eq!(
        report["digests"]["resolved_profile"],
        binding["profile_hash"]
    );
    assert_eq!(
        report["digests"]["normalized_table"],
        binding["source_hash"]
    );
    assert_eq!(
        report["digests"]["semantic_event_fingerprint"],
        binding["semantic_event_fingerprint"]
    );
    let replayed = mantra(&[
        "bind-data",
        &path("normalized.csv"),
        "--binding",
        &path("binding.json"),
        "--output",
        &path("replayed.json"),
    ]);
    assert!(replayed.status.success());
    assert_eq!(
        fs::read(path("replayed.json")).unwrap(),
        fs::read(path("events.json")).unwrap()
    );
}

#[test]
fn a_refused_adppk_import_writes_its_reports_and_nothing_bound() {
    let directory = temporary_directory("adppk-refused");
    let path = |name: &str| directory.join(name).to_str().unwrap().to_owned();
    // The first row's below-limit flag says yes and its numeric partner no.
    let source = fs::read_to_string(format!("{ADPPK}/single.adppk.csv"))
        .unwrap()
        .replacen(",Y,1,", ",Y,0,", 1);
    fs::write(path("source.csv"), source).unwrap();
    let refused = mantra(&[
        "bind-data",
        &path("source.csv"),
        "--adppk-request",
        &format!("{ADPPK}/single.request.json"),
        "--output",
        &path("events.json"),
        "--report-output",
        &path("binding-report.json"),
        "--provenance-output",
        &path("import-report.json"),
        "--resolved-binding-output",
        &path("binding.json"),
        "--normalized-output",
        &path("normalized.csv"),
    ]);
    assert!(!refused.status.success());
    let message = String::from_utf8_lossy(&refused.stderr).into_owned();
    assert!(
        message.contains("data row 0") && message.contains("[paired_flags_disagree]"),
        "{message}"
    );
    for absent in ["events.json", "binding.json", "normalized.csv"] {
        assert!(!directory.join(absent).exists(), "{absent}");
    }
    assert_eq!(
        json_at(&directory.join("binding-report.json"))["status"],
        "failed"
    );
    let report = json_at(&directory.join("import-report.json"));
    assert_eq!(
        report["refusals"][0]["cells"],
        json!({"BLQFL": "Y", "BLQFN": "0"})
    );
}

#[test]
fn a_source_is_bound_by_a_profile_or_an_adppk_request_and_not_both() {
    let source = format!("{ADPPK}/single.adppk.csv");
    let request = format!("{ADPPK}/single.request.json");
    let neither = mantra(&["bind-data", &source]);
    assert!(!neither.status.success());
    let both = mantra(&[
        "bind-data",
        &source,
        "--binding",
        &request,
        "--adppk-request",
        &request,
    ]);
    assert!(!both.status.success());
    let stray = mantra(&[
        "bind-data",
        &source,
        "--binding",
        &request,
        "--normalized-output",
        "x.csv",
    ]);
    assert!(!stray.status.success());
}
