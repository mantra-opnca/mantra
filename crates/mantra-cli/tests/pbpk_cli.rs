//! Issue #342: `mantra pbpk` reads the typed documents and writes what the library computes. Each
//! leaf is run on the committed demonstrators and its output checked against what the documents
//! say; a mismatch between documents is refused by name with a failing exit.

use serde_json::{json, Value};
use std::fs;
use std::path::PathBuf;
use std::process::{Command, Output};

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn fixture(name: &str) -> String {
    format!("fixtures/pbpk/{name}")
}

fn scratch(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("mantra-pbpk-cli-{}-{name}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir
}

fn pbpk(arguments: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_mantra"))
        .current_dir(root())
        .arg("pbpk")
        .args(arguments)
        .output()
        .unwrap()
}

fn stderr(output: &Output) -> String {
    String::from_utf8_lossy(&output.stderr).into_owned()
}

fn report(output: &Output) -> Value {
    assert!(output.status.success(), "{}", stderr(output));
    serde_json::from_slice(&output.stdout).unwrap_or_else(|e| panic!("stdout is JSON: {e}"))
}

fn read(path: &str) -> Value {
    serde_json::from_slice(&fs::read(root().join(path)).unwrap()).unwrap()
}

const IV: [&str; 4] = [
    "fixtures/pbpk/adult_reduced.system.json",
    "fixtures/pbpk/demo_iv.model.json",
    "--compound",
    "fixtures/pbpk/demo_iv.compound.json",
];

#[test]
fn compile_writes_an_ordinary_package_and_its_certificate_apart() {
    let dir = scratch("compile");
    let certificate = dir.join("certificate.json");
    let package = dir.join("package.json");
    let output = pbpk(&[
        "compile",
        IV[0],
        IV[1],
        IV[2],
        IV[3],
        "--certificate",
        certificate.to_str().unwrap(),
        "--output",
        package.to_str().unwrap(),
    ]);
    assert!(output.status.success(), "{}", stderr(&output));
    let package: Value = serde_json::from_slice(&fs::read(&package).unwrap()).unwrap();
    assert_eq!(package["schema_version"], "mantra.model-package/v1alpha5");
    let model = &package["scientific_model"];
    assert_eq!(model["components"].as_array().unwrap().len(), 1);
    assert_eq!(model["components"][0]["kind"], "generic_ode");
    // The model's five observations are the package's endpoints, and it has no random effect.
    let endpoints: Vec<&str> = model["endpoints"]
        .as_array()
        .unwrap()
        .iter()
        .map(|e| e["id"].as_str().unwrap())
        .collect();
    assert_eq!(
        endpoints,
        ["cp", "c_arterial", "c_liver", "c_rest", "urine"]
    );
    assert!(model["random_effects"].as_array().is_none_or(Vec::is_empty));
    // The package it prints is the one the inspector compiles.
    let inspected = Command::new(env!("CARGO_BIN_EXE_mantra"))
        .current_dir(root())
        .args(["inspect-model", dir.join("package.json").to_str().unwrap()])
        .output()
        .unwrap();
    assert!(inspected.status.success(), "{}", stderr(&inspected));
    let written = fs::read_to_string(&certificate).unwrap();
    let parsed: Value = serde_json::from_str(&written).unwrap();
    assert!(parsed.is_object());
    for construct in ["demo_iv:partition", "demo_iv:hepatic_clearance"] {
        assert!(written.contains(construct), "{construct} is in the map");
    }
    // The same documents without `--output` print the same package.
    let printed = report(&pbpk(&["compile", IV[0], IV[1], IV[2], IV[3]]));
    assert_eq!(printed, package);
    let _ = fs::remove_dir_all(dir);
}

#[test]
fn audit_follows_the_mass_of_each_arm_and_names_it() {
    let structural = report(&pbpk(&[
        "audit",
        IV[0],
        IV[1],
        IV[2],
        IV[3],
        "--threads",
        "1",
    ]));
    assert_eq!(structural["schema_version"], "mantra.pbpk-audit/v1alpha1");
    assert_eq!(structural["flows"]["balanced"], true);
    assert_eq!(structural["reactions"]["proved"], true);
    assert!(
        structural.get("mass_ledgers").is_none(),
        "no protocol, no ledger"
    );
    let output = pbpk(&[
        "audit",
        IV[0],
        IV[1],
        IV[2],
        IV[3],
        "--protocol",
        &fixture("demo_iv.protocol.json"),
        "--step",
        "2",
        "--threads",
        "1",
    ]);
    let with_protocol = report(&output);
    let ledgers = with_protocol["mass_ledgers"].as_array().unwrap();
    let subjects: Vec<&str> = ledgers
        .iter()
        .map(|l| l["subject"].as_str().unwrap())
        .collect();
    assert_eq!(subjects.len(), 2);
    assert!(subjects[0].starts_with("bolus:"), "{subjects:?}");
    assert!(subjects[1].starts_with("infusion:"), "{subjects:?}");
    for ledger in ledgers {
        assert_eq!(ledger["compound"], "demo_iv");
        assert_eq!(ledger["failed_rows"], 0);
        // The grid is the declared step over the arm's horizon: 0, 2, ..., 24.
        assert_eq!(ledger["rows"].as_array().unwrap().len(), 13);
        assert!(ledger["max_relative_residual"].as_f64().unwrap() < 1e-4);
        assert_eq!(ledger["rows"][12]["dosed"], 100.0);
    }
    assert_eq!(with_protocol["flows"], structural["flows"]);
}

#[test]
fn trial_reports_the_typical_subject_of_each_arm() {
    let output = pbpk(&[
        "trial",
        IV[0],
        IV[1],
        &fixture("demo_iv.protocol.json"),
        IV[2],
        IV[3],
        "--threads",
        "1",
    ]);
    let trial = report(&output);
    assert_eq!(trial["protocol"], "demo_iv_trial");
    assert_eq!(trial["threads"], 1);
    assert!(trial.get("population").is_none());
    let arms: Vec<&str> = trial["arms"]
        .as_array()
        .unwrap()
        .iter()
        .map(|a| a["id"].as_str().unwrap())
        .collect();
    assert_eq!(arms, ["bolus", "infusion"]);
    // A venous bolus starts at the dose over the venous volume: 100 mg in 3.7 L.
    let cmax = trial["metrics"]
        .as_array()
        .unwrap()
        .iter()
        .find(|m| m["arm"] == "bolus" && m["metric"] == "cmax")
        .unwrap();
    assert_eq!(cmax["status"], "ok");
    let value = cmax["value"].as_f64().unwrap();
    assert!((value - 100.0 / 3.7).abs() < 1e-3, "{value}");
    let ratios: Vec<&str> = trial["ratio_summaries"]
        .as_array()
        .unwrap()
        .iter()
        .map(|r| r["ratio"].as_str().unwrap())
        .collect();
    assert_eq!(ratios, ["auc_ratio", "cmax_ratio"]);
}

#[test]
fn a_population_ledger_gives_a_trial_its_subjects_and_another_models_is_refused() {
    let dir = scratch("population");
    let mut population = read(&fixture("demo.population.json"));
    population["size"] = json!(3);
    population["plausibility"][0]["read"] = json!({"kind": "at", "time": 8.0});
    population["plausibility"][0]["lower"] = json!(1e-9);
    population["plausibility"][0]["upper"] = json!(1e3);
    let mut protocol = read(&fixture("demo_oral.protocol.json"));
    protocol["arms"].as_array_mut().unwrap().truncate(1);
    protocol["arms"][0]["sampling"] = json!([{"observation": "cp", "times": [1.0, 4.0, 8.0]}]);
    protocol["exposure_metrics"] = json!([{"id": "auc_0_8", "observation": "cp", "kind": "auc",
        "window": {"start": 0.0, "end": 8.0}}]);
    protocol["exposure_ratios"] = json!([]);
    let write = |name: &str, value: &Value| {
        let path = dir.join(name);
        fs::write(&path, serde_json::to_vec(value).unwrap()).unwrap();
        path.to_str().unwrap().to_string()
    };
    let population = write("population.json", &population);
    let protocol = write("protocol.json", &protocol);
    let ledger = dir.join("ledger.ndjson");
    let ledger = ledger.to_str().unwrap();
    let oral = [
        "fixtures/pbpk/adult_whole_body.system.json",
        "fixtures/pbpk/demo_oral.model.json",
    ];
    let compound = fixture("demo_oral.compound.json");
    let drawn = report(&pbpk(&[
        "population",
        oral[0],
        oral[1],
        &protocol,
        &population,
        "--compound",
        &compound,
        "--ledger",
        ledger,
        "--threads",
        "1",
    ]));
    assert_eq!(drawn["requested"], 3);
    assert_eq!(drawn["ledger_rows"], 3);
    let accepted = drawn["accepted"].as_u64().unwrap();
    assert!(accepted > 0);
    // The ledger holds one line for the header and one for each candidate, accepted or not.
    let lines = fs::read_to_string(ledger).unwrap().lines().count();
    assert_eq!(lines, 4);
    let trial = report(&pbpk(&[
        "trial",
        oral[0],
        oral[1],
        &protocol,
        "--compound",
        &compound,
        "--ledger",
        ledger,
        "--threads",
        "1",
    ]));
    assert_eq!(trial["population"]["accepted"], accepted);
    assert_eq!(trial["population"]["ledger_sha256"], drawn["ledger_sha256"]);
    let subjects = trial["subjects"].as_array().unwrap();
    assert_eq!(subjects.len() as u64, accepted);
    assert!(subjects
        .iter()
        .all(|s| s["id"].as_str().unwrap().starts_with("vp_")));
    assert_eq!(trial["arms"][0]["subjects_simulated"], accepted);
    // The same ledger under the intravenous model: refused, nothing printed.
    let refused = pbpk(&[
        "trial",
        IV[0],
        IV[1],
        &fixture("demo_iv.protocol.json"),
        IV[2],
        IV[3],
        "--ledger",
        ledger,
    ]);
    assert!(!refused.status.success());
    assert!(refused.stdout.is_empty());
    assert!(stderr(&refused).contains("ledger"), "{}", stderr(&refused));
    let _ = fs::remove_dir_all(dir);
}

#[test]
fn calibrate_recovers_the_clearance_its_measurements_were_simulated_from() {
    let output = pbpk(&[
        "calibrate",
        IV[0],
        IV[1],
        &fixture("demo_iv.protocol.json"),
        &fixture("demo_iv.measurements.json"),
        &fixture("demo.analysis-request.json"),
        IV[2],
        IV[3],
        "--threads",
        "1",
    ]);
    let result = report(&output);
    assert!(result["failures"].as_array().is_none_or(Vec::is_empty));
    let estimate = |id: &str| {
        result["estimates"]
            .as_array()
            .unwrap()
            .iter()
            .find(|p| p["parameter"] == id)
            .unwrap_or_else(|| panic!("{id}"))["value"]
            .as_f64()
            .unwrap()
    };
    // The fixture was simulated at CLINT 65 L/h and KP_rest 1.3 with 5% proportional noise.
    let clint = estimate("demo_iv_CLINT");
    let kp = estimate("demo_iv_KP_rest");
    assert!((clint - 65.0).abs() / 65.0 < 0.1, "{clint}");
    assert!((kp - 1.3).abs() / 1.3 < 0.1, "{kp}");
    // Every other parameter is held where the documents put it.
    assert_eq!(estimate("demo_iv_KP_liver"), 2.5);
}

#[test]
fn credibility_reports_each_activity_and_never_an_endorsement() {
    let dir = scratch("credibility");
    let arguments = |plan: &str| {
        pbpk(&[
            "credibility",
            IV[0],
            IV[1],
            &fixture("demo_iv.protocol.json"),
            plan,
            IV[2],
            IV[3],
            "--threads",
            "1",
        ])
    };
    let output = arguments(&fixture("demo.credibility-plan.json"));
    let credibility = report(&output);
    let plan = read(&fixture("demo.credibility-plan.json"));
    let activities = plan["verification"].as_array().unwrap().len()
        + plan["validation"].as_array().unwrap().len();
    assert_eq!(credibility["results"].as_array().unwrap().len(), activities);
    assert_eq!(credibility["summary"]["verification_held"], 5);
    assert_eq!(credibility["summary"]["verification_failed"], 0);
    assert!(credibility["statement"]
        .as_str()
        .unwrap()
        .to_lowercase()
        .contains("not"));
    // An observation the prediction is nowhere near fails its criterion: the command still
    // writes the report, warns, and the failure is counted.
    let mut failing = plan.clone();
    failing["validation"][0]["observed"] = json!(1e6);
    let path = dir.join("plan.json");
    fs::write(&path, serde_json::to_vec(&failing).unwrap()).unwrap();
    let output = arguments(path.to_str().unwrap());
    let failed = report(&output);
    assert_eq!(
        failed["summary"]["validation_failed"].as_u64().unwrap(),
        credibility["summary"]["validation_failed"]
            .as_u64()
            .unwrap()
            + 1
    );
    assert!(
        stderr(&output).contains("failed its criterion"),
        "{}",
        stderr(&output)
    );
    let _ = fs::remove_dir_all(dir);
}

#[test]
fn documents_that_do_not_belong_together_are_refused_by_name() {
    // The intravenous model with the oral demonstrator's compound.
    let output = pbpk(&[
        "compile",
        IV[0],
        IV[1],
        "--compound",
        &fixture("demo_oral.compound.json"),
    ]);
    assert!(!output.status.success());
    assert!(output.stdout.is_empty());
    let message = stderr(&output);
    assert!(
        message.contains("demo_iv") && message.contains("demo_oral"),
        "{message}"
    );
    // The reduced model on the whole-body system.
    let output = pbpk(&[
        "audit",
        "fixtures/pbpk/adult_whole_body.system.json",
        IV[1],
        IV[2],
        IV[3],
    ]);
    assert!(!output.status.success());
    assert!(
        stderr(&output).contains("is built on system `adult_reduced`"),
        "{}",
        stderr(&output)
    );
    // A file that is not there.
    let output = pbpk(&[
        "compile",
        IV[0],
        "fixtures/pbpk/absent.model.json",
        IV[2],
        IV[3],
    ]);
    assert!(!output.status.success());
    assert!(
        stderr(&output).contains("absent.model.json"),
        "{}",
        stderr(&output)
    );
}
