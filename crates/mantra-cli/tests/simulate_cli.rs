//! `simulate`'s three paths beyond the plain eta-zero template of a single-level model: the
//! template of an occasion and of a group model, the occasion model driven by a parameter
//! uncertainty report (and its run bundle), and the refusals that keep the paths apart.

use mantra_types::math;
#[path = "../../support/evidence_platform.rs"]
mod evidence_platform;

use serde_json::Value;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

const IOV_MODEL: &str = "fixtures/one_compartment_oral_iov_formulation.model.json";
const IOV_EVENTS: &str = "fixtures/one_compartment_oral_iov.events.json";
const GROUP_MODEL: &str = "fixtures/one_compartment_iv_bolus_group_only.model.json";
const GROUP_EVENTS: &str = "fixtures/one_compartment_iv_bolus_group_iov.events.json";

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn scratch(label: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "mantra-simulate-cli-{label}-{}",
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

fn failure_of(args: &[&str]) -> String {
    let output = mantra(args);
    assert!(!output.status.success(), "{args:?} should have failed");
    assert!(
        output.stdout.is_empty(),
        "a refused simulation prints nothing"
    );
    String::from_utf8(output.stderr).unwrap()
}

fn read_json(path: impl AsRef<Path>) -> Value {
    serde_json::from_slice(&fs::read(path).unwrap()).unwrap()
}

fn path_str(path: &Path) -> &str {
    path.to_str().unwrap()
}

fn simulate_to(dir: &Path, name: &str, args: &[&str]) -> Value {
    let out = dir.join(name);
    let mut full = vec!["simulate"];
    full.extend_from_slice(args);
    full.extend_from_slice(&["--output", path_str(&out)]);
    succeeded(&full);
    read_json(out)
}

#[test]
fn an_occasion_model_template_is_its_stochastic_simulation_with_every_effect_switched_off() {
    let dir = scratch("occasion_template");
    let template = simulate_to(&dir, "template.json", &[IOV_MODEL, IOV_EVENTS]);
    let stochastic = simulate_to(
        &dir,
        "stochastic.json",
        &[
            IOV_MODEL,
            IOV_EVENTS,
            "--replicates",
            "2",
            "--no-random-effects",
            "--no-residual-noise",
        ],
    );
    // Two independent branches of the command (the zero-latent template, and the occasion-aware
    // stochastic engine run with no effects drawn) must give one prediction per record.
    let template = template.as_array().unwrap();
    let records = stochastic["records"].as_array().unwrap();
    assert_eq!(template.len(), 10);
    assert_eq!(records.len(), 2 * template.len());
    for (replicate, chunk) in records.chunks(template.len()).enumerate() {
        for (row, record) in template.iter().zip(chunk) {
            assert_eq!(record["replicate"], replicate);
            assert_eq!(row["subject"], record["subject"]);
            assert_eq!(row["source_row"], record["source_row"]);
            assert_eq!(row["prediction"], record["prediction"], "{row}");
            assert_eq!(row["record_state"], record["record_state"]);
            // With no noise an observed record's simulated value is its prediction; a missing
            // record is predicted but has no simulated observation, and is not turned into one.
            match row["record_state"].as_str().unwrap() {
                "observed" => assert_eq!(record["simulated_observation"], record["prediction"]),
                "missing" => assert_eq!(record["simulated_observation"], Value::Null),
                other => panic!("unexpected record state {other}"),
            }
        }
    }
    // An observed record keeps its observation beside the prediction, a missing one has none.
    assert_eq!(template[0]["record_state"], "observed");
    assert!(template[0]["observation"].is_number());
    let missing: Vec<&Value> = template
        .iter()
        .filter(|row| row["record_state"] == "missing")
        .collect();
    assert_eq!(missing.len(), 1);
    assert_eq!(missing[0]["observation"], Value::Null);
    let _ = fs::remove_dir_all(dir);
}

#[test]
fn a_group_model_template_is_the_closed_form_at_a_zero_group_effect() {
    let dir = scratch("group_template");
    let template = simulate_to(&dir, "template.json", &[GROUP_MODEL, GROUP_EVENTS]);
    let rows = template.as_array().unwrap();
    assert_eq!(rows.len(), 16);
    // CL = 4 and V = 20; the dataset gives 100 mg at t = 0 and again at t = 12, so the prediction
    // is the sum of two one-compartment decays: sum over doses of 100/20 exp(-0.2 (t - t_dose)).
    let closed_form = |t: f64| -> f64 {
        [0.0, 12.0]
            .iter()
            .filter(|&&dose_time| dose_time <= t)
            .map(|dose_time| 100.0 / 20.0 * math::exp(-0.2 * (t - dose_time)))
            .sum()
    };
    for row in rows {
        let t = row["time"].as_f64().unwrap();
        let predicted = row["prediction"].as_f64().unwrap();
        let expected = closed_form(t);
        assert!(
            (predicted - expected).abs() <= 1e-9 * expected,
            "t={t}: {predicted} vs {expected}"
        );
    }
    assert_eq!(rows[0]["subject"], "g0s0");
    // The same predictions come out of the stochastic path with the effects off.
    let stochastic = simulate_to(
        &dir,
        "stochastic.json",
        &[
            GROUP_MODEL,
            GROUP_EVENTS,
            "--replicates",
            "2",
            "--no-random-effects",
            "--no-residual-noise",
        ],
    );
    let records = stochastic["records"].as_array().unwrap();
    for (row, record) in rows.iter().zip(records) {
        assert_eq!(row["prediction"], record["prediction"]);
    }
    let _ = fs::remove_dir_all(dir);
}

/// A fitted occasion model's parameter uncertainty report with `draws` draws, written to `dir`.
fn occasion_uncertainty_report(dir: &Path, draws: Option<&str>) -> PathBuf {
    let fit = dir.join("fit.json");
    let mut args = vec![
        "fit-occasion",
        IOV_MODEL,
        IOV_EVENTS,
        "--max-iterations",
        "40",
    ];
    if let Some(draws) = draws {
        args.extend_from_slice(&["--uncertainty-draws", draws]);
    }
    args.extend_from_slice(&["--output", path_str(&fit)]);
    succeeded(&args);
    let report = dir.join("uncertainty.json");
    fs::write(
        &report,
        serde_json::to_vec(&read_json(&fit)["uncertainty"]).unwrap(),
    )
    .unwrap();
    report
}

#[test]
fn an_occasion_model_simulates_one_replicate_per_uncertainty_draw_and_bundles_the_run() {
    let dir = scratch("occasion_uncertainty");
    let report_path = occasion_uncertainty_report(&dir, Some("4"));
    let uncertainty = read_json(&report_path);
    let qualified = uncertainty["qualification"]["qualified"].as_bool().unwrap();

    // An unqualified report is not used unless the caller says so.
    let simulate_args = |extra: &[&str]| -> Vec<String> {
        let mut args: Vec<String> = [
            "simulate",
            IOV_MODEL,
            IOV_EVENTS,
            "--replicates",
            "4",
            "--seed",
            "5",
            "--capture-failures",
            "--parameter-uncertainty-report",
            path_str(&report_path),
        ]
        .iter()
        .map(|s| s.to_string())
        .collect();
        args.extend(extra.iter().map(|s| s.to_string()));
        args
    };
    if !qualified {
        let args = simulate_args(&[]);
        let refs: Vec<&str> = args.iter().map(String::as_str).collect();
        let stderr = failure_of(&refs);
        assert!(
            stderr.contains(
                "occasion parameter uncertainty report is unqualified; explicit caller opt-in is required"
            ),
            "{stderr}"
        );
    }

    let bundle = dir.join("bundle");
    let output = dir.join("simulation.json");
    let args = simulate_args(&[
        "--allow-unqualified-parameter-uncertainty",
        "--bundle",
        path_str(&bundle),
        "--output",
        path_str(&output),
    ]);
    let refs: Vec<&str> = args.iter().map(String::as_str).collect();
    let printed = succeeded(&refs);
    assert!(
        printed.stdout.is_empty(),
        "--output takes the report; the bundle is on disk"
    );
    let report = read_json(&output);
    assert_eq!(
        report["schema_version"],
        "mantra.occasion-simulation-report-with-parameter-uncertainty/v1alpha1"
    );
    // One consumed draw per replicate, and the report says it used an unqualified source.
    assert_eq!(report["consumed_draws"].as_array().unwrap().len(), 4);
    assert_eq!(report["source"]["qualified"], qualified);
    assert_eq!(report["source"]["accepted_unqualified"], !qualified);

    let manifest = read_json(bundle.join("manifest.json"));
    assert_eq!(
        manifest["command"],
        "simulate-occasion-with-parameter-uncertainty"
    );
    assert_eq!(
        manifest["status"],
        if qualified { "success" } else { "partial" }
    );
    assert_eq!(manifest["warnings_count"], u64::from(!qualified));
    assert_eq!(
        manifest["failures_count"].as_u64().unwrap() as usize,
        report["simulation"]["failures"].as_array().unwrap().len()
    );
    let listed: Vec<(String, String, String)> = manifest["artifacts"]
        .as_array()
        .unwrap()
        .iter()
        .map(|a| {
            (
                a["name"].as_str().unwrap().to_string(),
                a["path"].as_str().unwrap().to_string(),
                a["kind"].as_str().unwrap().to_string(),
            )
        })
        .collect();
    assert_eq!(
        listed,
        [
            (
                "configuration",
                "configuration.json",
                "occasion_uncertainty_simulation_configuration"
            ),
            (
                "parameter-uncertainty",
                "parameter-uncertainty.json",
                "occasion_parameter_uncertainty_report"
            ),
            (
                "simulation",
                "simulation.json",
                "occasion_parameter_uncertainty_simulation_report"
            ),
        ]
        .map(|(a, b, c)| (a.to_string(), b.to_string(), c.to_string()))
    );
    // The bundle holds the inputs the run used and the report it wrote.
    assert_eq!(read_json(bundle.join("simulation.json")), report);
    assert_eq!(
        read_json(bundle.join("parameter-uncertainty.json")),
        uncertainty
    );
    let configuration = read_json(bundle.join("configuration.json"));
    assert_eq!(configuration["simulation"]["seed"], 5);
    assert_eq!(configuration["simulation"]["replicates"], 4);
    assert_eq!(
        configuration["allow_unqualified_parameter_uncertainty"],
        true
    );
    let verified: Value =
        serde_json::from_slice(&succeeded(&["verify-bundle", path_str(&bundle)]).stdout).unwrap();
    assert_eq!(verified["valid"], true);
    assert_eq!(verified["verified_files"], 6);

    // Without --output the manifest is printed and the report stays in the bundle.
    let second = dir.join("second");
    let args = simulate_args(&[
        "--allow-unqualified-parameter-uncertainty",
        "--bundle",
        path_str(&second),
    ]);
    let refs: Vec<&str> = args.iter().map(String::as_str).collect();
    let printed: Value = serde_json::from_slice(&succeeded(&refs).stdout).unwrap();
    assert_eq!(printed, read_json(second.join("manifest.json")));
    // The draws are keyed by seed and draw, so the same run gives the same report.
    assert_eq!(read_json(second.join("simulation.json")), report);
    let _ = fs::remove_dir_all(dir);
}

#[test]
fn an_occasion_simulation_needs_draws_and_exactly_one_replicate_for_each() {
    let dir = scratch("occasion_uncertainty_refusals");
    let covariance_only = occasion_uncertainty_report(&dir, None);
    let stderr = failure_of(&[
        "simulate",
        IOV_MODEL,
        IOV_EVENTS,
        "--replicates",
        "3",
        "--allow-unqualified-parameter-uncertainty",
        "--parameter-uncertainty-report",
        path_str(&covariance_only),
    ]);
    assert!(
        stderr.contains(
            "occasion parameter uncertainty report contains covariance only; simulation requires draws"
        ),
        "{stderr}"
    );

    let with_draws = dir.join("with_draws");
    fs::create_dir_all(&with_draws).unwrap();
    let report = occasion_uncertainty_report(&with_draws, Some("4"));
    let stderr = failure_of(&[
        "simulate",
        IOV_MODEL,
        IOV_EVENTS,
        "--replicates",
        "3",
        "--allow-unqualified-parameter-uncertainty",
        "--parameter-uncertainty-report",
        path_str(&report),
    ]);
    assert!(
        stderr.contains(
            "simulation requires exactly 3 evaluated successful occasion uncertainty draws"
        ),
        "{stderr}"
    );
    assert!(stderr.contains("report has 4 requested"), "{stderr}");

    // The report belongs to one model: the same model with another starting value is refused.
    let mut edited: Value = read_json(root().join(IOV_MODEL));
    let value = &mut edited["scientific_model"]["parameters"][0]["value"];
    *value = Value::from(value.as_f64().unwrap() * 1.1);
    let other_model = dir.join("other.model.json");
    fs::write(&other_model, serde_json::to_vec(&edited).unwrap()).unwrap();
    let stderr = failure_of(&[
        "simulate",
        path_str(&other_model),
        IOV_EVENTS,
        "--replicates",
        "4",
        "--allow-unqualified-parameter-uncertainty",
        "--parameter-uncertainty-report",
        path_str(&report),
    ]);
    assert!(
        stderr.contains(
            "occasion parameter uncertainty report does not match the supplied model package"
        ),
        "{stderr}"
    );
    let _ = fs::remove_dir_all(dir);
}

#[test]
fn simulate_keeps_its_paths_apart_by_refusing_options_that_belong_to_another() {
    let dir = scratch("refusals");
    let bundle = dir.join("bundle");
    let oral = [
        "fixtures/one_compartment_oral.model.json",
        "fixtures/one_compartment_oral.events.json",
    ];

    // The zero-eta template is a report only: a bundle is refused by name and none is written.
    let stderr = failure_of(&["simulate", oral[0], oral[1], "--bundle", path_str(&bundle)]);
    assert!(
        stderr.contains("the zero-eta template is a report only"),
        "{stderr}"
    );
    assert!(!bundle.exists());
    // A stochastic simulation is a result (issue #274): its bundle holds the configuration and
    // the report and passes the standalone verifier.
    let output = Command::new(env!("CARGO_BIN_EXE_mantra"))
        .current_dir(root())
        .args([
            "simulate",
            oral[0],
            oral[1],
            "--replicates",
            "2",
            "--bundle",
            path_str(&bundle),
        ])
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let manifest: Value = read_json(bundle.join("manifest.json"));
    assert_eq!(manifest["command"], "simulate");
    let kinds: Vec<&str> = manifest["artifacts"]
        .as_array()
        .unwrap()
        .iter()
        .map(|a| a["kind"].as_str().unwrap())
        .collect();
    assert_eq!(kinds, ["simulation_configuration", "simulation_report"]);
    let report = mantra_api::bundle::verify_run_bundle(&bundle).unwrap();
    assert!(report.valid, "{:?}", report.errors);
    fs::remove_dir_all(&bundle).unwrap();

    // A held-parameter request and a parameter uncertainty report are not yet combined.
    let stderr = failure_of(&[
        "simulate",
        oral[0],
        oral[1],
        "--held-request",
        "fixtures/one_compartment_oral.held-request.json",
        "--parameter-uncertainty-report",
        "validation/simulation/reports/parameter_uncertainty_source.json",
    ]);
    assert!(
        stderr.contains(
            "--held-request is not yet supported together with --parameter-uncertainty-report"
        ),
        "{stderr}"
    );

    // There is no typical individual of a mixture without choosing a class.
    let stderr = failure_of(&[
        "simulate",
        "validation/population_mixture/fixtures/two_class_recovery.model.json",
        oral[1],
    ]);
    assert!(
        stderr.contains(
            "simulate's zero-eta template prediction does not support a population_mixture model"
        ),
        "{stderr}"
    );
    // ... but its stochastic simulation draws and reports a class per subject.
    let stochastic = simulate_to(
        &dir,
        "mixture.json",
        &[
            "validation/population_mixture/fixtures/two_class_recovery.model.json",
            oral[1],
            "--replicates",
            "2",
            "--seed",
            "3",
        ],
    );
    assert_eq!(stochastic["records"].as_array().unwrap().len(), 24);
    let _ = fs::remove_dir_all(dir);
}

#[test]
fn a_single_level_uncertainty_simulation_reproduces_the_committed_report_and_bundles_the_run() {
    let dir = scratch("single_level_uncertainty");
    let model = "validation/geometric_uncertainty/fixtures/positive_initial.model.json";
    let events = "fixtures/one_compartment_oral.events.json";
    let source = "validation/simulation/reports/parameter_uncertainty_source.json";
    let args = |extra: &[&str]| -> Vec<String> {
        let mut args: Vec<String> = [
            "simulate",
            model,
            events,
            "--replicates",
            "20",
            "--seed",
            "20260901",
            "--parameter-uncertainty-report",
            source,
        ]
        .iter()
        .map(|s| s.to_string())
        .collect();
        args.extend(extra.iter().map(|s| s.to_string()));
        args
    };
    let run = |extra: &[&str]| -> Output {
        let owned = args(extra);
        let refs: Vec<&str> = owned.iter().map(String::as_str).collect();
        succeeded(&refs)
    };

    // The report is byte-for-byte the one `just validation` commits for this command.
    let report_path = dir.join("report.json");
    let bundle = dir.join("bundle");
    let output = run(&[
        "--bundle",
        path_str(&bundle),
        "--output",
        path_str(&report_path),
    ]);
    assert!(output.stdout.is_empty());
    let committed =
        root().join("validation/simulation/reports/oral_simulation_parameter_uncertainty.json");
    // The report names the threads it ran on, which is the machine's and never changes a result.
    let without_threads = |mut report: serde_json::Value| {
        report["simulation"]["provenance"]
            .as_object_mut()
            .expect("the report names its provenance")
            .remove("threads")
            .expect("the provenance names the threads");
        report
    };
    if !evidence_platform::off_evidence_platform("the committed simulation report") {
        assert_eq!(
            without_threads(read_json(&report_path)),
            without_threads(read_json(committed))
        );
    }

    let manifest = read_json(bundle.join("manifest.json"));
    assert_eq!(manifest["command"], "simulate-with-parameter-uncertainty");
    let report = read_json(&report_path);
    let qualified = report["source"]["qualified"].as_bool().unwrap();
    assert_eq!(
        manifest["status"],
        if qualified { "success" } else { "partial" }
    );
    assert_eq!(manifest["warnings_count"], u64::from(!qualified));
    assert_eq!(
        manifest["failures_count"].as_u64().unwrap() as usize,
        report["simulation"]["failures"]
            .as_array()
            .map_or(0, Vec::len)
    );
    let kinds: Vec<(&str, &str, &str)> = manifest["artifacts"]
        .as_array()
        .unwrap()
        .iter()
        .map(|a| {
            (
                a["name"].as_str().unwrap(),
                a["path"].as_str().unwrap(),
                a["kind"].as_str().unwrap(),
            )
        })
        .collect();
    assert_eq!(
        kinds,
        [
            (
                "configuration",
                "configuration.json",
                "uncertainty_simulation_configuration"
            ),
            (
                "parameter-uncertainty",
                "parameter-uncertainty.json",
                "parameter_uncertainty_report"
            ),
            (
                "simulation",
                "simulation.json",
                "parameter_uncertainty_simulation_report"
            ),
        ]
    );
    // The bundled inputs are the ones the run consumed, and the bundled report is the report.
    assert_eq!(read_json(bundle.join("simulation.json")), report);
    assert_eq!(
        read_json(bundle.join("parameter-uncertainty.json")),
        read_json(root().join(source))
    );
    let configuration = read_json(bundle.join("configuration.json"));
    assert_eq!(configuration["simulation"]["seed"], 20260901u64);
    assert_eq!(configuration["simulation"]["replicates"], 20);
    assert_eq!(
        configuration["allow_unqualified_parameter_uncertainty"],
        false
    );
    let verified: Value =
        serde_json::from_slice(&succeeded(&["verify-bundle", path_str(&bundle)]).stdout).unwrap();
    assert_eq!(verified["valid"], true);
    assert_eq!(verified["verified_files"], 6);

    // Without --output the manifest is printed and the report is only in the bundle.
    let second = dir.join("second");
    let printed: Value =
        serde_json::from_slice(&run(&["--bundle", path_str(&second)]).stdout).unwrap();
    assert_eq!(printed, read_json(second.join("manifest.json")));
    assert_eq!(read_json(second.join("simulation.json")), report);
    let _ = fs::remove_dir_all(dir);
}
