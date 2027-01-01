//! The request preview (issue #189, the 11 November workflow comment, section 4): `mantra job
//! submit --dry-run` prints the request as it would be submitted and creates nothing. A fit is
//! resolved by the fit arm itself up to its first evaluation, so its configuration is the one
//! the run records, every option says whether it is the default, and what the fit would refuse
//! is the preview's refusal in the fit's own words.

use serde_json::Value;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn scratch(label: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "mantra-request-preview-{label}-{}",
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir
}

fn s(path: &Path) -> String {
    path.display().to_string()
}

fn mantra(args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_mantra"))
        .current_dir(root())
        .args(args)
        .output()
        .unwrap()
}

fn preview(jobs: &Path, command: &[&str]) -> Value {
    let mut args = vec!["job", "submit", "--jobs-root"];
    let jobs = s(jobs);
    args.push(&jobs);
    args.push("--dry-run");
    args.push("--");
    args.extend_from_slice(command);
    let output = mantra(&args);
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    serde_json::from_slice(&output.stdout).unwrap()
}

const MODEL: &str = "validation/basic/fixtures/simple_initial.model.json";
const EVENTS: &str = "validation/basic/fixtures/simple_population.events.json";

fn setting<'a>(preview: &'a Value, flag: &str) -> &'a Value {
    preview["settings"]
        .as_array()
        .unwrap()
        .iter()
        .find(|s| s["flag"] == flag)
        .unwrap_or_else(|| panic!("{flag} in {preview:#}"))
}

#[test]
fn a_fit_preview_is_the_configuration_the_fit_records_and_creates_nothing() {
    let dir = scratch("fit");
    let jobs = dir.join("jobs");
    let bundle = dir.join("fit-bundle");
    let command = [
        "fit",
        MODEL,
        EVENTS,
        "--bundle",
        &s(&bundle),
        "--max-iterations",
        "2",
        "--no-uncertainty",
    ];
    let shown = preview(&jobs, &command);
    assert_eq!(shown["schema_version"], "mantra.request-preview/v1alpha1");
    assert_eq!(shown["status"], "ready", "{shown:#}");
    assert!(shown["refusals"].as_array().unwrap().is_empty());
    assert!(!jobs.exists(), "a dry run creates no jobs root");
    assert!(!bundle.exists());
    // Given and default settings are told apart.
    assert_eq!(setting(&shown, "--max-iterations")["default"], false);
    assert_eq!(setting(&shown, "--max-iterations")["value"][0], "2");
    assert_eq!(setting(&shown, "--optimizer")["default"], true);
    assert_eq!(setting(&shown, "--optimizer")["value"][0], "rtr");
    assert_eq!(setting(&shown, "--population-objective")["default"], true);
    // The inputs by digest and identity.
    let inputs = shown["inputs"].as_array().unwrap();
    let model = inputs.iter().find(|i| i["role"] == "model").unwrap();
    let events = inputs.iter().find(|i| i["role"] == "events").unwrap();
    assert_eq!(
        model["sha256"],
        mantra_api::bundle::compute_sha256(&fs::read(root().join(MODEL)).unwrap())
    );
    assert!(model["identity"].as_str().unwrap().len() == 64);
    assert_eq!(events["detail"], "72 records, 8 subjects");
    // The fit as it resolved, by the objective's own name.
    let fit = &shown["fit"];
    assert_eq!(fit["objective"], "LaplaceContinuous");
    assert_eq!(fit["optimizer"], "rtr");
    assert_eq!(fit["latent_structure"], "single-level");
    assert_eq!(fit["max_iterations"], 2);
    assert_eq!(fit["uncertainty"], "none (--no-uncertainty)");
    assert!(shown["runtime_policy"].is_object());
    assert_eq!(shown["result"]["kind"], "bundle");
    assert_eq!(shown["result_exists"], false);
    // Run the same command: the configuration it records is the one previewed.
    let mut args = vec!["--"];
    args.clear();
    args.extend_from_slice(&command);
    let output = mantra(&args);
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let recorded: Value =
        serde_json::from_slice(&fs::read(bundle.join("configuration.json")).unwrap()).unwrap();
    assert_eq!(fit["configuration"], recorded);
    let policy: Value =
        serde_json::from_slice(&fs::read(bundle.join("runtime-policy.json")).unwrap()).unwrap();
    assert_eq!(shown["runtime_policy"], policy);
    // A preview over an existing result says it would not be written over.
    let again = preview(&jobs, &command);
    assert_eq!(again["status"], "refused");
    assert_eq!(again["result_exists"], true);
    assert!(
        again["refusals"][0]
            .as_str()
            .unwrap()
            .contains("without --overwrite"),
        "{again:#}"
    );
}

#[test]
fn what_the_fit_refuses_is_the_previews_refusal_in_the_fits_words() {
    let dir = scratch("refused");
    let jobs = dir.join("jobs");
    let bundle = s(&dir.join("b"));
    for (extra, words) in [
        (
            vec!["--optimizer", "gage"],
            "is a population search and needs a search request",
        ),
        (
            vec!["--latent-coordinates", "non-centered"],
            "only the joint simultaneous step carries the random effects",
        ),
        (
            vec!["--uncertainty-draws", "10", "--no-uncertainty"],
            "--no-uncertainty cannot be combined",
        ),
        (
            vec!["--held-request", "fixtures/one_compartment_oral.model.json"],
            "held",
        ),
    ] {
        let mut command = vec!["fit", MODEL, EVENTS, "--bundle", &bundle];
        command.extend(extra.iter().copied());
        let shown = preview(&jobs, &command);
        assert_eq!(shown["status"], "refused", "{extra:?}: {shown:#}");
        let refusal = shown["refusals"][0].as_str().unwrap();
        assert!(refusal.contains(words), "{extra:?}: {refusal}");
        assert!(shown.get("fit").is_none(), "{extra:?}");
    }
    // A population too small for Omega is refused by the fitter's own check, before a job
    // exists (a walkthrough's preview said `ready` for a job that then failed).
    let shown = preview(
        &jobs,
        &[
            "fit",
            "fixtures/one_compartment_oral.model.json",
            "fixtures/one_compartment_oral.events.json",
            "--bundle",
            &bundle,
        ],
    );
    assert_eq!(shown["status"], "refused", "{shown:#}");
    assert!(shown["refusals"][0]
        .as_str()
        .unwrap()
        .contains("not well-posed with fewer subjects than Omega has free parameters"));
    // An evaluation moves no parameter, so the same population is ready to be scored.
    let shown = preview(
        &jobs,
        &[
            "fit",
            "fixtures/one_compartment_oral.model.json",
            "fixtures/one_compartment_oral.events.json",
            "--optimizer",
            "importance-sampling",
            "--population-objective",
            "importance-sampling-continuous",
            "--no-uncertainty",
            "--bundle",
            &bundle,
        ],
    );
    assert_eq!(shown["status"], "ready", "{shown:#}");
    // An objective that is not the default is named as the result will name it.
    let shown = preview(
        &jobs,
        &[
            "fit",
            MODEL,
            EVENTS,
            "--bundle",
            &bundle,
            "--agq-nodes",
            "3",
        ],
    );
    assert_eq!(shown["status"], "ready", "{shown:#}");
    assert_eq!(shown["fit"]["objective"], "AdaptiveGaussHermiteContinuous");
    assert_eq!(setting(&shown, "--agq-nodes")["default"], false);
    // A destination under a file cannot be written; one under a directory not made yet can.
    let file = dir.join("a-file");
    fs::write(&file, b"").unwrap();
    let under_file = s(&file.join("runs/fit.json"));
    let shown = preview(&jobs, &["fit", MODEL, EVENTS, "--output", &under_file]);
    assert_eq!(shown["status"], "refused");
    assert!(shown["refusals"][0]
        .as_str()
        .unwrap()
        .contains("a-file is a file, not a directory"));
    let later = s(&dir.join("later/runs/fit.json"));
    let shown = preview(&jobs, &["fit", MODEL, EVENTS, "--output", &later]);
    assert_eq!(shown["status"], "ready", "{shown:#}");
    assert!(shown["notices"][0]
        .as_str()
        .unwrap()
        .contains("does not exist yet; the command makes it"));
    assert!(!jobs.exists(), "no refusal creates a job");
    // What the submitter refuses before any preview is refused as a submission is.
    let output = mantra(&[
        "job",
        "submit",
        "--jobs-root",
        &s(&jobs),
        "--dry-run",
        "--",
        "fit",
        MODEL,
        EVENTS,
    ]);
    assert!(!output.status.success());
    assert!(String::from_utf8_lossy(&output.stderr).contains("never on stdout"));
    let output = mantra(&[
        "job",
        "submit",
        "--dry-run",
        "--wait",
        "--",
        "fit",
        MODEL,
        EVENTS,
        "--bundle",
        &bundle,
    ]);
    assert!(!output.status.success(), "--dry-run and --wait conflict");
}

#[test]
fn another_commands_preview_names_its_inputs_settings_and_destination() {
    let dir = scratch("simulate");
    let jobs = dir.join("jobs");
    let out = s(&dir.join("sim.json"));
    let shown = preview(
        &jobs,
        &[
            "simulate",
            "fixtures/one_compartment_oral.model.json",
            "fixtures/one_compartment_oral.events.json",
            "--output",
            &out,
            "--threads",
            "2",
            "--generic-ode-rtol",
            "1e-6",
        ],
    );
    assert_eq!(shown["status"], "ready", "{shown:#}");
    assert_eq!(shown["command"], "simulate");
    // A flag every command takes is a setting of this one, once.
    assert_eq!(setting(&shown, "--generic-ode-rtol")["value"][0], "1e-6");
    assert_eq!(setting(&shown, "--generic-ode-rtol")["default"], false);
    let settings = shown["settings"].as_array().unwrap();
    let flags: std::collections::BTreeSet<_> =
        settings.iter().map(|s| s["flag"].as_str()).collect();
    assert_eq!(flags.len(), settings.len());
    assert!(shown.get("fit").is_none());
    assert!(shown["checked"]
        .as_str()
        .unwrap()
        .contains("found when it runs"));
    assert_eq!(shown["result"]["kind"], "output");
    assert_eq!(shown["runtime_policy"]["num_threads"], 2);
    assert_eq!(setting(&shown, "--threads")["default"], false);
    assert_eq!(shown["inputs"].as_array().unwrap().len(), 2);
    assert!(!jobs.exists());
}
