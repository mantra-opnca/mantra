//! Live status on the command line (issue #76): off a terminal the default is silent and stdout is
//! exactly the result; a requested stream is versioned JSON lines; a refused or impossible
//! destination fails before any work; and no result, report, bundle artifact, trace or failure
//! count depends on whether status is on, at any thread count.

use serde_json::Value;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output, Stdio};

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn mantra(args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_mantra"))
        .current_dir(root())
        .args(args)
        .output()
        .unwrap()
}

fn succeeded(output: &Output) {
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
}

fn temporary_directory(label: &str) -> PathBuf {
    let path = std::env::temp_dir().join(format!("mantra-progress-{label}-{}", std::process::id()));
    let _ = fs::remove_dir_all(&path);
    fs::create_dir_all(&path).unwrap();
    path
}

const MODEL: &str = "validation/basic/fixtures/simple_initial.model.json";
const EVENTS: &str = "validation/basic/fixtures/simple_population.events.json";

/// Status forced on, verbose, as JSON lines in `file`, at the shortest interval.
fn status_on(file: &Path) -> Vec<String> {
    [
        "--progress",
        "on",
        "--progress-format",
        "jsonl",
        "--progress-file",
        file.to_str().unwrap(),
        "--verbosity",
        "verbose",
        "--progress-interval",
        "250ms",
    ]
    .map(str::to_string)
    .to_vec()
}

fn events(file: &Path) -> Vec<Value> {
    let schema: Value = serde_json::from_slice(
        &fs::read(root().join("schemas/progress-event.schema.json")).unwrap(),
    )
    .unwrap();
    let validator = jsonschema::validator_for(&schema).unwrap();
    let text = fs::read_to_string(file).unwrap();
    text.lines()
        .map(|line| {
            assert!(line.len() <= 16 * 1024);
            assert!(!line.contains('\x1b'), "{line}");
            let event: Value = serde_json::from_str(line).unwrap();
            if let Err(error) = validator.validate(&event) {
                panic!("{line}: {error}");
            }
            event
        })
        .collect()
}

#[test]
fn off_a_terminal_the_default_is_silent_and_stdout_is_the_result() {
    let fit = [MODEL, EVENTS, "--max-iterations", "3", "--no-uncertainty"];
    let plain = mantra(&[&["fit"][..], &fit].concat());
    succeeded(&plain);
    for flags in [
        &["--progress", "off"][..],
        &["--verbosity", "verbose"],
        &["-q"],
        &["--progress-format", "jsonl"],
        &["--color", "always"],
        &["--progress-destination", "stderr"],
    ] {
        let output = mantra(&[&["fit"][..], &fit, flags].concat());
        succeeded(&output);
        assert_eq!(output.stdout, plain.stdout, "{flags:?}");
        assert!(
            output.stderr.is_empty(),
            "{flags:?}: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        let result: Value = serde_json::from_slice(&output.stdout).unwrap();
        assert!(result.get("iterations").is_some());
    }
    assert!(plain.stderr.is_empty());
}

#[test]
fn forced_status_keeps_stdout_the_result() {
    // A result on stdout: forced status goes to stderr, never into the result.
    let output = mantra(&[
        "fit",
        MODEL,
        EVENTS,
        "--max-iterations",
        "3",
        "--no-uncertainty",
        "--progress",
        "on",
        "--color",
        "always",
        "-v",
    ]);
    succeeded(&output);
    let result: Value = serde_json::from_slice(&output.stdout).unwrap();
    assert!(result.get("iterations").is_some());
    let stderr = String::from_utf8(output.stderr).unwrap();
    assert!(stderr.contains("mantra fit completed"), "{stderr}");
    // Not a terminal: one line per event, no redraw.
    assert!(!stderr.contains('\r'), "{stderr:?}");
}

#[test]
fn a_refused_destination_or_an_impossible_file_fails_before_any_work() {
    let output = mantra(&[
        "fit",
        "no-such-model.json",
        "no-such-events.json",
        "--progress-destination",
        "stdout",
    ]);
    assert!(!output.status.success());
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        stderr.contains("--progress-destination stdout would mix"),
        "{stderr}"
    );
    assert!(
        stderr.contains("--output") && stderr.contains("--progress-file"),
        "{stderr}"
    );
    assert!(
        !stderr.contains("no-such-model"),
        "inputs were read: {stderr}"
    );
    assert!(output.stdout.is_empty());

    let directory = temporary_directory("impossible-file");
    let result = directory.join("fit.json");
    let output = mantra(&[
        "fit",
        MODEL,
        EVENTS,
        "--output",
        result.to_str().unwrap(),
        "--progress-file",
        directory.join("missing/dir/status.jsonl").to_str().unwrap(),
    ]);
    assert!(!output.status.success());
    assert!(
        String::from_utf8_lossy(&output.stderr).contains("create progress file"),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(!result.exists(), "the fit ran");

    // The result going to a file, status may take stdout.
    let output = mantra(&[
        "fit",
        MODEL,
        EVENTS,
        "--max-iterations",
        "2",
        "--no-uncertainty",
        "--output",
        result.to_str().unwrap(),
        "--progress-destination",
        "stdout",
        "--progress",
        "on",
    ]);
    succeeded(&output);
    assert!(String::from_utf8_lossy(&output.stdout).contains("mantra fit completed"));
    assert!(result.exists());
}

/// The `run_partial` count's kind, and how many failure records the result itself carries.
type FailureCount = (&'static str, fn(&Value) -> u64);

struct Case {
    label: &'static str,
    args: Vec<String>,
    partial: Option<FailureCount>,
}

fn strings(args: &[&str]) -> Vec<String> {
    args.iter().map(|arg| arg.to_string()).collect()
}

fn cases(directory: &Path) -> Vec<Case> {
    let mut request: Value = serde_json::from_slice(
        &fs::read(root().join("validation/design_sampling/fixtures/oral.design-request.json"))
            .unwrap(),
    )
    .unwrap();
    request["search"]["comparators"]["grid_points"] = 8.into();
    request["search"]["comparators"]["euclidean"] = false.into();
    request["search"]["starts"] = 4.into();
    request["simulation_estimation"]["replicates"] = 16.into();
    let design_request = directory.join("design-request.json");
    fs::write(
        &design_request,
        serde_json::to_vec_pretty(&request).unwrap(),
    )
    .unwrap();
    let errors = "validation/error-handling/fixtures";
    let geometric = "validation/geometric_uncertainty";
    vec![
        Case {
            label: "fit",
            args: strings(&["fit", MODEL, EVENTS, "--threads", "2"]),
            partial: None,
        },
        Case {
            label: "fit-captured-failures",
            args: strings(&[
                "fit",
                &format!("{errors}/oral_1eta_lognormal.model.json"),
                &format!("{errors}/mixed_population.events.json"),
                "--capture-failures",
                "--max-iterations",
                "6",
                "--no-uncertainty",
            ]),
            partial: Some(("failed_subjects", |result| {
                result["population_evaluation"]["failures"]
                    .as_array()
                    .unwrap()
                    .len() as u64
            })),
        },
        Case {
            label: "simulate",
            args: strings(&[
                "simulate",
                "fixtures/one_compartment_oral.model.json",
                "fixtures/one_compartment_oral.events.json",
                "--replicates",
                "200",
                "--seed",
                "7",
                "--threads",
                "3",
            ]),
            partial: None,
        },
        Case {
            label: "information",
            args: strings(&[
                "information",
                MODEL,
                EVENTS,
                "--kind",
                "monte_carlo_expected_fim",
                "--samples",
                "40",
            ]),
            partial: None,
        },
        Case {
            label: "sir",
            args: strings(&[
                "sir",
                &format!("{geometric}/fixtures/positive_initial.model.json"),
                &format!("{geometric}/fixtures/population.events.json"),
                "--fit-result",
                &format!("{geometric}/reports/positive_fit.json"),
                "--request",
                "validation/sir/fixtures/conventional.sir-request.json",
                "--threads",
                "2",
            ]),
            partial: None,
        },
        Case {
            label: "explore",
            args: strings(&[
                "explore",
                "validation/explore/fixtures/simple.model.json",
                "validation/explore/fixtures/simple.events.json",
                "validation/explore/fixtures/cl_held.request.json",
            ]),
            partial: None,
        },
        Case {
            label: "design-sampling",
            args: strings(&[
                "design-sampling",
                "validation/design_sampling/fixtures/oral.model.json",
                "validation/design_sampling/fixtures/oral.events.json",
                design_request.to_str().unwrap(),
                "--threads",
                "2",
            ]),
            partial: None,
        },
    ]
}

/// A result with the wall-clock durations a report measures (`design-sampling`'s
/// `wall_seconds`), which no two runs share, and the keys in `drop`, set to null.
fn comparable(bytes: &[u8], drop: &[&str]) -> Value {
    fn mask(value: &mut Value, drop: &[&str]) {
        match value {
            Value::Object(map) => {
                for (key, entry) in map.iter_mut() {
                    if key.ends_with("wall_seconds") || drop.contains(&key.as_str()) {
                        *entry = Value::Null;
                    } else {
                        mask(entry, drop);
                    }
                }
            }
            Value::Array(items) => items.iter_mut().for_each(|item| mask(item, drop)),
            _ => {}
        }
    }
    let mut value: Value = serde_json::from_slice(bytes).unwrap();
    mask(&mut value, drop);
    value
}

#[test]
fn status_never_changes_a_result_and_its_stream_follows_the_schema() {
    let directory = temporary_directory("invariance");
    for case in cases(&directory) {
        let off = directory.join(format!("{}-off.json", case.label));
        let on = directory.join(format!("{}-on.json", case.label));
        let status = directory.join(format!("{}.jsonl", case.label));
        let mut args = case.args.clone();
        args.extend(strings(&[
            "--output",
            off.to_str().unwrap(),
            "--progress",
            "off",
        ]));
        succeeded(&mantra(
            &args.iter().map(String::as_str).collect::<Vec<_>>(),
        ));
        let mut args = case.args.clone();
        args.extend(strings(&["--output", on.to_str().unwrap()]));
        args.extend(status_on(&status));
        let output = mantra(&args.iter().map(String::as_str).collect::<Vec<_>>());
        succeeded(&output);
        assert!(output.stdout.is_empty(), "{}", case.label);
        let (off, on_bytes) = (fs::read(&off).unwrap(), fs::read(&on).unwrap());
        if case.label == "design-sampling" {
            assert_eq!(
                comparable(&off, &[]),
                comparable(&on_bytes, &[]),
                "{}",
                case.label
            );
        } else {
            assert_eq!(off, on_bytes, "{}: status changed the result", case.label);
        }
        let stream = events(&status);
        assert_eq!(stream[0]["event"], "run_started", "{}", case.label);
        assert_eq!(stream[0]["command"], case.args[0].as_str());
        for (index, event) in stream.iter().enumerate() {
            assert_eq!(event["sequence"], index as u64, "{}", case.label);
        }
        let last = stream.last().unwrap();
        let result: Value = serde_json::from_slice(&fs::read(&on).unwrap()).unwrap();
        match case.partial {
            None => assert_eq!(last["event"], "run_completed", "{}: {last}", case.label),
            Some((kind, count)) => {
                let failures = count(&result);
                assert!(
                    failures > 0,
                    "{}: the fixture captured no failure",
                    case.label
                );
                assert_eq!(last["event"], "run_partial", "{}", case.label);
                assert_eq!(last["counts"][kind], failures, "{}", case.label);
            }
        }
        // The artifact is named, and every phase that started completed.
        assert!(stream
            .iter()
            .any(|event| event["event"] == "artifact_written"
                && event["path"] == on.to_str().unwrap()));
        let started = stream
            .iter()
            .filter(|e| e["event"] == "phase_started")
            .count();
        let completed = stream
            .iter()
            .filter(|e| e["event"] == "phase_completed")
            .count();
        assert_eq!(started, completed, "{}", case.label);
        if case.label == "information" {
            assert!(stream.iter().any(|event| event["event"] == "phase_started"
                && event["information_kind"] == "monte_carlo_expected_fim"));
        }
    }
}

#[test]
fn status_adds_no_dependence_on_the_thread_count() {
    let directory = temporary_directory("threads");
    let mut results = Vec::new();
    for threads in ["1", "4"] {
        let off = directory.join(format!("fit-{threads}-off.json"));
        let on = directory.join(format!("fit-{threads}.json"));
        let status = directory.join(format!("fit-{threads}.jsonl"));
        let fit = ["fit", MODEL, EVENTS, "--threads", threads, "--output"];
        succeeded(&mantra(&[&fit[..], &[off.to_str().unwrap()]].concat()));
        let mut args = strings(&[&fit[..], &[on.to_str().unwrap()]].concat());
        args.extend(status_on(&status));
        succeeded(&mantra(
            &args.iter().map(String::as_str).collect::<Vec<_>>(),
        ));
        assert_eq!(
            fs::read(&off).unwrap(),
            fs::read(&on).unwrap(),
            "{threads} threads"
        );
        results.push(fs::read(&on).unwrap());
    }
    // The result records the thread count it was asked for, and nothing else differs.
    assert_ne!(results[0], results[1]);
    assert_eq!(
        comparable(&results[0], &["num_threads"]),
        comparable(&results[1], &["num_threads"])
    );
}

/// The process's own stream status was sent to is closed: status stops, the result is written.
#[test]
fn a_closed_status_stream_neither_fails_nor_changes_the_run() {
    let directory = temporary_directory("closed");
    let expected = directory.join("expected.json");
    succeeded(&mantra(&[
        "fit",
        MODEL,
        EVENTS,
        "--output",
        expected.to_str().unwrap(),
    ]));
    for (destination, closed_stdout) in [("stderr", false), ("stdout", true)] {
        let output = directory.join(format!("closed-{destination}.json"));
        let mut command = Command::new(env!("CARGO_BIN_EXE_mantra"));
        command
            .current_dir(root())
            .args([
                "fit",
                MODEL,
                EVENTS,
                "--output",
                output.to_str().unwrap(),
                "--progress",
                "on",
                "--progress-destination",
                destination,
                "-v",
                "--progress-interval",
                "250ms",
            ])
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        let mut child = command.spawn().unwrap();
        // Close the read end at once.
        if closed_stdout {
            drop(child.stdout.take());
        } else {
            drop(child.stderr.take());
        }
        let status = child.wait().unwrap();
        assert!(status.success(), "{destination}");
        assert_eq!(fs::read(&output).unwrap(), fs::read(&expected).unwrap());
    }
}

#[test]
fn quiet_keeps_the_audit_warning_and_says_nothing_else() {
    let directory = temporary_directory("quiet");
    let result = directory.join("fit.json");
    let output = mantra(&[
        "fit",
        MODEL,
        EVENTS,
        "--max-iterations",
        "2",
        "--no-uncertainty",
        "--conditional-hessian-flag-below",
        "1e300",
        "--output",
        result.to_str().unwrap(),
        "-q",
        "--progress",
        "on",
        "--progress-destination",
        "stderr",
    ]);
    succeeded(&output);
    let fit: Value = serde_json::from_slice(&fs::read(&result).unwrap()).unwrap();
    let message = fit["conditional_hessian_audit"]["message"]
        .as_str()
        .unwrap();
    assert_eq!(
        String::from_utf8_lossy(&output.stderr).trim(),
        format!("warning: {message}")
    );
    // At `normal` the same warning is also counted in the summary.
    let output = mantra(&[
        "fit",
        MODEL,
        EVENTS,
        "--max-iterations",
        "2",
        "--no-uncertainty",
        "--conditional-hessian-flag-below",
        "1e300",
        "--output",
        result.to_str().unwrap(),
        "--progress",
        "on",
        "--progress-destination",
        "stderr",
    ]);
    succeeded(&output);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert_eq!(
        stderr.matches(&format!("warning: {message}")).count(),
        1,
        "{stderr}"
    );
    assert!(stderr.contains("warn  1 warning"), "{stderr}");
}

#[test]
fn a_failed_run_ends_its_structured_stream_with_the_failure_even_when_quiet() {
    let directory = temporary_directory("failed");
    let status = directory.join("status.jsonl");
    let output = mantra(&[
        "fit",
        "no-such-model.json",
        EVENTS,
        "-q",
        "--progress-format",
        "jsonl",
        "--progress-file",
        status.to_str().unwrap(),
    ]);
    assert!(!output.status.success());
    let stream = events(&status);
    assert_eq!(stream.len(), 1, "{stream:?}");
    assert_eq!(stream[0]["event"], "run_failed");
    assert_eq!(stream[0]["level"], "quiet");
    assert!(stream[0]["message"]
        .as_str()
        .unwrap()
        .contains("no-such-model.json"));
    // The error itself is still the process's diagnostic.
    assert!(String::from_utf8_lossy(&output.stderr).contains("no-such-model.json"));
}
