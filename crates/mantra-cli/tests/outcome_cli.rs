//! `MANTRA_OUTCOME` and `MANTRA_FRONTEND` through the binary (issues #464, #463,
//! `docs/cli-output.md` "The outcome record"): each status written with its warnings or its error
//! chain, exits and streams as without the variable, and the declared frontend recorded in a
//! bundle's environment alone and in no detached job's.

use mantra_cli::outcome::{CommandOutcome, OutcomeStatus};
use serde_json::{json, Value};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::time::{Duration, Instant};

const MODEL: &str = "validation/basic/fixtures/simple_initial.model.json";
const EVENTS: &str = "validation/basic/fixtures/simple_population.events.json";
const FRONTEND: &str = r#"{"name": "my-tool", "version": "1.2", "call": "refit()"}"#;

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn scratch(label: &str) -> PathBuf {
    let dir =
        std::env::temp_dir().join(format!("mantra-outcome-cli-{label}-{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir
}

fn mantra(args: &[&str], variables: &[(&str, &str)]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_mantra"))
        .current_dir(root())
        .env_remove("MANTRA_OUTCOME")
        .env_remove("MANTRA_FRONTEND")
        .envs(variables.iter().copied())
        .args(args)
        .output()
        .unwrap()
}

fn read(path: &Path) -> Value {
    serde_json::from_slice(&fs::read(path).unwrap()).unwrap()
}

/// Runs `args` with and without the variable, holds the two to one exit status, stdout and
/// stderr, and returns the outcome with the plain run.
fn outcome(dir: &Path, args: &[&str]) -> (CommandOutcome, Output) {
    let file = dir.join("outcome.json");
    fs::write(&file, "left by an earlier run").unwrap();
    let plain = mantra(args, &[]);
    let told = mantra(args, &[("MANTRA_OUTCOME", file.to_str().unwrap())]);
    assert_eq!(plain.status.code(), told.status.code(), "{args:?}");
    assert_eq!(plain.stdout, told.stdout, "{args:?}");
    assert_eq!(plain.stderr, told.stderr, "{args:?}");
    (serde_json::from_value(read(&file)).unwrap(), plain)
}

#[test]
fn every_way_to_end_is_written_and_changes_no_exit_or_stream() {
    let dir = scratch("statuses");
    for args in [
        &["units", "mg", "--to", "ug"][..],
        &["--help"],
        &["--version"],
    ] {
        let (found, plain) = outcome(&dir, args);
        assert_eq!(plain.status.code(), Some(0));
        assert_eq!(found.status, OutcomeStatus::Success, "{args:?}");
        assert!(found.error.is_empty() && found.warnings.is_empty() && found.failures.is_empty());
    }

    // A refused command line, whose text is clap's own.
    let (found, plain) = outcome(&dir, &["fit", "--no-such-flag"]);
    assert_eq!(plain.status.code(), Some(2));
    assert_eq!(found.status, OutcomeStatus::Error);
    assert_eq!(
        found.error,
        [String::from_utf8(plain.stderr).unwrap().trim_end()]
    );

    // An error with its cause, outermost first.
    let (found, plain) = outcome(&dir, &["inspect-model", "no-such.model.json"]);
    assert_eq!(plain.status.code(), Some(1));
    assert_eq!(found.status, OutcomeStatus::Error);
    assert_eq!(found.error[0], "read no-such.model.json");
    assert!(found.error.len() > 1, "{:?}", found.error);

    // A command that reports its subject's failure and exits 1.
    let broken = dir.join("broken-bundle");
    fs::create_dir_all(&broken).unwrap();
    let written = mantra(
        &[
            "evaluate-population",
            MODEL,
            EVENTS,
            "--bundle",
            broken.join("run").to_str().unwrap(),
        ],
        &[],
    );
    assert!(written.status.success());
    let estimates = fs::read_dir(broken.join("run"))
        .unwrap()
        .map(|entry| entry.unwrap().path())
        .find(|path| path.is_file() && !path.ends_with("manifest.json"))
        .unwrap();
    fs::write(&estimates, "changed").unwrap();
    let (found, plain) = outcome(
        &dir,
        &["verify-bundle", broken.join("run").to_str().unwrap()],
    );
    assert_eq!(plain.status.code(), Some(1));
    assert_eq!(found.status, OutcomeStatus::Failure);
    assert!(found.error.is_empty());
    let _ = fs::remove_dir_all(&dir);
}

/// A fit kept without its uncertainty (issue #323) exits 0, and only the record says at once
/// that its result is incomplete, what failed and what it warned of.
#[test]
fn an_incomplete_result_is_partial_with_its_failures_and_warnings() {
    let dir = scratch("partial");
    let mut package = read(&root().join(MODEL));
    for parameter in package["scientific_model"]["parameters"]
        .as_array_mut()
        .unwrap()
    {
        if parameter["role"] == "residual" {
            parameter["value"] = 1e-9.into();
        }
    }
    let model = dir.join("collapsed.model.json");
    fs::write(&model, package.to_string()).unwrap();
    // Its metric is indefinite far past the one ridge this request allows.
    let request = dir.join("one-ridge.json");
    fs::write(
        &request,
        r#"{"schema_version":"mantra.parameter-uncertainty-request/v1alpha1","regularization":{"initial_relative_ridge":1e-6,"multiplier":10.0,"maximum_attempts":1}}"#,
    )
    .unwrap();
    let (found, plain) = outcome(
        &dir,
        &[
            "fit",
            model.to_str().unwrap(),
            EVENTS,
            "--max-iterations",
            "0",
            "--capture-failures",
            "--uncertainty-request",
            request.to_str().unwrap(),
        ],
    );
    assert_eq!(plain.status.code(), Some(0));
    assert_eq!(found.status, OutcomeStatus::Partial);
    assert_eq!(found.failures["uncertainty_unavailable"], 1);
    let printed = String::from_utf8(plain.stderr).unwrap();
    assert!(!found.warnings.is_empty());
    for warning in &found.warnings {
        assert!(
            printed.contains(&format!("warning: {warning}")),
            "{warning}"
        );
    }
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn a_declared_frontend_is_in_the_bundles_environment_and_nowhere_else() {
    let dir = scratch("frontend");
    let bundle = dir.join("run");
    let args = [
        "evaluate-population",
        MODEL,
        EVENTS,
        "--overwrite",
        "--bundle",
        bundle.to_str().unwrap(),
    ];
    let manifest = |variables: &[(&str, &str)]| {
        let output = mantra(&args, variables);
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        let mut manifest = read(&bundle.join("manifest.json"));
        for own in ["bundle_id", "created_at"] {
            manifest.as_object_mut().unwrap().remove(own);
        }
        manifest
    };
    let plain = manifest(&[]);
    assert!(plain["environment"].get("frontend").is_none());
    let mut told = manifest(&[("MANTRA_FRONTEND", FRONTEND)]);
    let environment = told["environment"].as_object_mut().unwrap();
    assert_eq!(
        environment.remove("frontend").unwrap(),
        json!({"name": "my-tool", "version": "1.2", "call": "refit()"})
    );
    assert_eq!(told, plain);
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn a_variable_that_cannot_be_honoured_is_refused_before_any_work() {
    let dir = scratch("refused");
    let file = dir.join("outcome.json");
    for (value, says) in [
        ("my-tool", "MANTRA_FRONTEND is not a JSON object"),
        (r#"{"name": "t", "version": "1"}"#, "MANTRA_FRONTEND is not"),
        (
            r#"{"name": " ", "version": "1", "call": ""}"#,
            "MANTRA_FRONTEND has an empty",
        ),
    ] {
        let output = mantra(
            &["units", "mg"],
            &[
                ("MANTRA_FRONTEND", value),
                ("MANTRA_OUTCOME", file.to_str().unwrap()),
            ],
        );
        assert_eq!(output.status.code(), Some(1));
        assert!(output.stdout.is_empty());
        let stderr = String::from_utf8(output.stderr).unwrap();
        assert!(stderr.contains(says), "{stderr}");
        let found: CommandOutcome = serde_json::from_value(read(&file)).unwrap();
        assert_eq!(found.status, OutcomeStatus::Error);
        assert!(found.error[0].contains(says));
    }
    for path in [dir.as_path(), &dir.join("absent/outcome.json")] {
        let output = mantra(
            &["units", "mg"],
            &[("MANTRA_OUTCOME", path.to_str().unwrap())],
        );
        assert_eq!(output.status.code(), Some(1));
        assert!(output.stdout.is_empty());
        assert!(String::from_utf8(output.stderr)
            .unwrap()
            .contains("MANTRA_OUTCOME"));
    }
    let _ = fs::remove_dir_all(&dir);
}

/// The submission's own outcome is the submission's; the job it starts records no frontend and
/// does not write over the file.
#[test]
fn a_detached_job_gets_neither_variable() {
    let dir = scratch("job");
    let (jobs, bundle, file) = (dir.join("jobs"), dir.join("run"), dir.join("outcome.json"));
    let output = mantra(
        &[
            "job",
            "submit",
            "--jobs-root",
            jobs.to_str().unwrap(),
            "--",
            "evaluate-population",
            MODEL,
            EVENTS,
            "--bundle",
            bundle.to_str().unwrap(),
        ],
        &[
            ("MANTRA_FRONTEND", FRONTEND),
            ("MANTRA_OUTCOME", file.to_str().unwrap()),
        ],
    );
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert_eq!(read(&file)["status"], "success");
    fs::remove_file(&file).unwrap();
    let job = fs::read_dir(&jobs)
        .unwrap()
        .map(|entry| entry.unwrap().path())
        .find(|path| path.is_dir())
        .unwrap();
    let started = Instant::now();
    while !job.join("exit.json").exists() {
        assert!(started.elapsed() < Duration::from_secs(60), "{job:?}");
        std::thread::sleep(Duration::from_millis(50));
    }
    let manifest = read(&bundle.join("manifest.json"));
    assert!(manifest["environment"].get("frontend").is_none());
    assert!(!file.exists());
    let _ = fs::remove_dir_all(&dir);
}
