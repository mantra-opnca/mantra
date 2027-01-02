//! Probing a running command (issue #417): a run whose stdout and stderr are discarded keeps a
//! status snapshot another process reads with `mantra status`; a signal rewrites it within one
//! wake-up of the reporter; a population search reports its generations, the stop of each run,
//! in order; and no result depends on whether a snapshot is kept, at any thread count.

use serde_json::Value;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output, Stdio};
use std::time::{Duration, Instant};

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn scratch(label: &str) -> PathBuf {
    let path = std::env::temp_dir().join(format!("mantra-status-{label}-{}", std::process::id()));
    let _ = fs::remove_dir_all(&path);
    fs::create_dir_all(&path).unwrap();
    path
}

/// `mantra` with its snapshots kept in `runs`, nothing inherited from the environment.
fn mantra(runs: &Path) -> Command {
    let mut command = Command::new(env!("CARGO_BIN_EXE_mantra"));
    command
        .current_dir(root())
        .env("MANTRA_STATUS_DIR", runs)
        .env_remove("MANTRA_STATUS_SNAPSHOT");
    command
}

fn run(runs: &Path, args: &[&str]) -> Output {
    mantra(runs).args(args).output().unwrap()
}

fn succeeded(output: &Output) {
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
}

const MODEL: &str = "validation/basic/fixtures/simple_initial.model.json";
const EVENTS: &str = "validation/basic/fixtures/simple_population.events.json";
const SLOW_MODEL: &str = "validation/global_start/fixtures/tcl_viral.model.json";
const SLOW_EVENTS: &str = "validation/global_start/fixtures/tcl_viral.events.json";

/// A CMA-ES search of the `generic_ode` viral model: a few seconds of generations of 8.
fn slow_search(directory: &Path, evaluations: u64) -> PathBuf {
    let path = directory.join("search.json");
    let request = serde_json::json!({
        "schema_version": "mantra.global-search-request/v1alpha2",
        "algorithm": {"kind": "cma_es", "population": 8, "initial_step": 0.3,
                      "initial_mean": "package_start", "restarts": {"kind": "none"},
                      "injection": {"seeded": []}},
        "coordinates": [{"target": {"kind": "parameter", "id": "BETA"}, "range": {"chart_offset": [-0.5, 0.5]}},
                        {"target": {"kind": "parameter", "id": "DELTA"}, "range": {"chart_offset": [-0.5, 0.5]}},
                        {"target": {"kind": "parameter", "id": "CLEAR"}, "range": {"chart_offset": [-0.5, 0.5]}}],
        "held": "package_values", "box_policy": {"kind": "reflect"},
        "budget": {"evaluations": evaluations}, "seed": 417,
        "stops": {"sigma_tolerance": 1e-9, "flat_window": 8, "flat_resolution": 1e-9,
                  "max_consecutive_refusals": 2}
    });
    fs::write(&path, serde_json::to_vec(&request).unwrap()).unwrap();
    path
}

/// The snapshot `mantra status PID --format jsonl` prints.
fn status_of(runs: &Path, pid: u32) -> Option<Value> {
    let output = run(runs, &["status", &pid.to_string(), "--format", "jsonl"]);
    output
        .status
        .success()
        .then(|| serde_json::from_slice(&output.stdout).unwrap())
}

fn wait_for(limit: Duration, mut done: impl FnMut() -> bool) -> bool {
    let start = Instant::now();
    while start.elapsed() < limit {
        if done() {
            return true;
        }
        std::thread::sleep(Duration::from_millis(20));
    }
    false
}

/// Fails under: a snapshot written only when status is shown (here it is off, both streams
/// discarded), a file readable by others, a signal that does not reach the reporter, or a run
/// that never marks its snapshot ended.
#[test]
fn a_run_with_its_streams_discarded_is_read_while_it_runs_and_a_signal_rewrites_it() {
    let directory = scratch("probe");
    let runs = directory.join("runs");
    let search = slow_search(&directory, 40);
    let mut child = mantra(&runs)
        .args([
            "fit",
            SLOW_MODEL,
            SLOW_EVENTS,
            "--optimizer",
            "cma-es",
            "--search-request",
            search.to_str().unwrap(),
            "--no-uncertainty",
            "--progress-interval",
            "60s",
        ])
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .unwrap();
    let pid = child.id();
    let mut running = None;
    assert!(
        wait_for(Duration::from_secs(60), || {
            running = status_of(&runs, pid).filter(|s| s["ended"] == false);
            running.is_some()
        }),
        "no running snapshot appeared"
    );
    let running = running.unwrap();
    assert_eq!(running["schema_version"], "mantra.status-snapshot/v1alpha1");
    assert_eq!(running["pid"], pid);
    assert_eq!(running["command"], "fit");
    assert_eq!(running["events"][0]["event"], "run_started");
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let mode = |path: &Path| fs::metadata(path).unwrap().permissions().mode() & 0o777;
        assert_eq!(mode(&runs), 0o700);
        assert_eq!(mode(&runs.join(format!("{pid}.json"))), 0o600);
        // At a 60 s interval nothing rewrites the file but the signal.
        let writes = running["writes"].as_u64().unwrap();
        let signalled = Command::new("kill")
            .args(["-USR1", &pid.to_string()])
            .status()
            .unwrap();
        assert!(signalled.success());
        assert!(
            wait_for(Duration::from_secs(2), || status_of(&runs, pid)
                .is_some_and(
                    |s| s["ended"] == true || s["writes"].as_u64().unwrap() > writes
                )),
            "the signal did not rewrite the snapshot"
        );
    }
    assert!(child.wait().unwrap().success());
    let ended = status_of(&runs, pid).expect("an ended snapshot stays until listed");
    assert_eq!(ended["ended"], true);
    assert_eq!(
        ended["events"].as_array().unwrap().last().unwrap()["event"],
        "run_completed"
    );
    // Listing shows the ended run once and removes its file.
    let listed = run(&runs, &["status"]);
    succeeded(&listed);
    let text = String::from_utf8_lossy(&listed.stdout);
    assert!(
        text.contains(&pid.to_string()) && text.contains("[ended]"),
        "{text}"
    );
    assert!(!runs.join(format!("{pid}.json")).exists());
    let again = run(&runs, &["status", &pid.to_string()]);
    assert!(!again.status.success());
}

/// Fails under: generations reported out of order or after their run's stop, a stop without its
/// test's name, or a search whose events never reach the stream.
#[test]
fn a_population_search_reports_its_generations_then_its_stop_in_order() {
    let directory = scratch("search");
    let runs = directory.join("runs");
    let search = slow_search(&directory, 24);
    let stream = directory.join("progress.jsonl");
    succeeded(&run(
        &runs,
        &[
            "fit",
            SLOW_MODEL,
            SLOW_EVENTS,
            "--optimizer",
            "cma-es",
            "--search-request",
            search.to_str().unwrap(),
            "--no-uncertainty",
            "--output",
            directory.join("fit.json").to_str().unwrap(),
            "--progress-format",
            "jsonl",
            "--progress-file",
            stream.to_str().unwrap(),
            "--progress-interval",
            "250ms",
        ],
    ));
    let events: Vec<Value> = fs::read_to_string(&stream)
        .unwrap()
        .lines()
        .map(|line| serde_json::from_str(line).unwrap())
        .collect();
    let search: Vec<&Value> = events
        .iter()
        .filter(|e| e["event"].as_str().unwrap().starts_with("search_"))
        .collect();
    let generations: Vec<u64> = search
        .iter()
        .filter(|e| e["event"] == "search_generation")
        .map(|e| e["search"]["generation"].as_u64().unwrap())
        .collect();
    assert!(!generations.is_empty(), "{search:?}");
    assert!(
        generations.windows(2).all(|w| w[0] < w[1]),
        "{generations:?}"
    );
    let last = search.last().unwrap();
    assert_eq!(last["event"], "search_stopped", "{search:?}");
    assert_eq!(last["message"], "budget_exhausted");
    let result: Value =
        serde_json::from_slice(&fs::read(directory.join("fit.json")).unwrap()).unwrap();
    let recorded = result["global_search"]["generations"]
        .as_array()
        .unwrap()
        .len() as u64;
    assert_eq!(
        *generations.last().unwrap(),
        recorded - 1,
        "the last generation is shown"
    );
}

/// Fails under: a snapshot that reaches the computation (a seed, a sum order, a trace entry), at
/// one thread or several.
#[test]
fn a_snapshot_changes_no_result_at_any_thread_count() {
    let directory = scratch("bytes");
    let runs = directory.join("runs");
    for threads in ["1", "2", "8"] {
        let mut results = Vec::new();
        for snapshot in ["off", "on"] {
            let output = directory.join(format!("fit-{threads}-{snapshot}.json"));
            succeeded(&run(
                &runs,
                &[
                    "fit",
                    MODEL,
                    EVENTS,
                    "--threads",
                    threads,
                    "--status-snapshot",
                    snapshot,
                    "--progress-interval",
                    "250ms",
                    "--output",
                    output.to_str().unwrap(),
                ],
            ));
            results.push(fs::read(&output).unwrap());
        }
        assert_eq!(results[0], results[1], "{threads} threads");
    }
    // `--status-snapshot off` wrote nothing; `on` left one ended snapshot per run.
    let kept = fs::read_dir(&runs).unwrap().count();
    assert_eq!(kept, 3);
}

/// `MANTRA_STATUS_SNAPSHOT=off` is what `auto` means for a script; the flag still wins.
#[test]
fn the_environment_sets_what_auto_means_and_the_flag_wins() {
    let directory = scratch("environment");
    let runs = directory.join("runs");
    let fit = |extra: &[&str]| {
        let mut command = mantra(&runs);
        command
            .env("MANTRA_STATUS_SNAPSHOT", "off")
            .args(["fit", MODEL, EVENTS]);
        command
            .args(extra)
            .args(["--output", directory.join("fit.json").to_str().unwrap()]);
        succeeded(&command.output().unwrap());
    };
    fit(&[]);
    assert!(!runs.exists() || fs::read_dir(&runs).unwrap().count() == 0);
    fit(&["--status-snapshot", "on"]);
    assert_eq!(fs::read_dir(&runs).unwrap().count(), 1);
}

/// Snapshots of runs that are gone, on another host, or ended are told apart, and a listing
/// removes only those that are over.
#[test]
fn a_run_that_is_gone_one_elsewhere_and_one_that_ended_are_told_apart() {
    let directory = scratch("states");
    let runs = directory.join("runs");
    succeeded(&run(
        &runs,
        &[
            "fit",
            MODEL,
            EVENTS,
            "--max-iterations",
            "1",
            "--no-uncertainty",
            "--status-snapshot",
            "on",
        ],
    ));
    let written = fs::read_dir(&runs).unwrap().next();
    let ended = written.expect("a snapshot").unwrap().path();
    let snapshot: Value = serde_json::from_slice(&fs::read(&ended).unwrap()).unwrap();
    assert_eq!(snapshot["ended"], true);
    // A process that has exited, so that its id names no running one.
    let mut gone = Command::new(env!("CARGO_BIN_EXE_mantra"));
    let mut gone = gone.arg("--version").stdout(Stdio::null()).spawn().unwrap();
    gone.wait().unwrap();
    let keep = |pid: u32, host: Option<&str>, elapsed: u64| {
        let mut other = snapshot.clone();
        other["pid"] = pid.into();
        other["ended"] = false.into();
        other["elapsed_ms"] = elapsed.into();
        if let Some(host) = host {
            other["hostname"] = host.into();
        }
        fs::write(runs.join(format!("{pid}.json")), other.to_string()).unwrap();
    };
    keep(gone.id(), None, 125_000);
    keep(1, Some("a-node-elsewhere"), 7_500_000);
    let text = |args: &[&str]| {
        let output = run(&runs, args);
        let all = [output.stdout, output.stderr].concat();
        (output.status.success(), String::from_utf8(all).unwrap())
    };
    let stale = gone.id().to_string();
    let (good, said) = text(&["status", &stale]);
    assert!(good && said.contains("for 2m05s"), "{said}");
    assert!(said.contains("stopped without finishing"), "{said}");
    let (good, said) = text(&["status", &stale, "--follow"]);
    assert!(
        !good && said.contains("stopped without finishing"),
        "{said}"
    );
    let (good, said) = text(&["status", &snapshot["pid"].to_string(), "--follow"]);
    assert!(good && said.contains(", ended"), "{said}");
    let (good, said) = text(&["status", "--follow"]);
    assert!(!good && said.contains("give its PID"), "{said}");
    let (good, listed) = text(&["status"]);
    assert!(good, "{listed}");
    let line = |word: &str| listed.lines().find(|l| l.contains(word));
    assert!(
        line("[stale]").is_some_and(|l| l.contains(&stale)),
        "{listed}"
    );
    assert!(line("[ended]").is_some(), "{listed}");
    assert!(line("2h05m").is_some_and(|l| !l.contains('[')), "{listed}");
    // The two that are over were listed once; the one elsewhere may still run.
    let (_, listed) = text(&["status", "--format", "jsonl"]);
    let left: Value = serde_json::from_str(listed.trim()).unwrap();
    assert_eq!(left["hostname"], "a-node-elsewhere");
    fs::remove_file(runs.join("1.json")).unwrap();
    let (_, none) = text(&["status"]);
    assert!(none.contains("no run keeps a status snapshot"), "{none}");
    fs::remove_dir_all(&directory).unwrap();
}
