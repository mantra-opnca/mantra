//! The `mantra-ui` executable off-screen: `--headless`, `--script`, `--frames`, `--dump`,
//! `--measure` and every `--theme`, plus the refusals it gives before any terminal is touched.

// Off unix the tests that use some of these are compiled out (issue #369).
#![cfg_attr(not(unix), allow(dead_code, unused_imports))]

use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn golden() -> String {
    root()
        .join("validation/run-bundle/golden_bundle")
        .display()
        .to_string()
}

fn ui(args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_mantra-ui"))
        .current_dir(root())
        .args(args)
        .output()
        .unwrap()
}

fn stdout(output: &Output) -> String {
    String::from_utf8_lossy(&output.stdout).into_owned()
}

fn stderr(output: &Output) -> String {
    String::from_utf8_lossy(&output.stderr).into_owned()
}

#[test]
fn a_scripted_headless_run_dumps_its_last_frame_and_writes_its_measurements() {
    let dir = std::env::temp_dir().join(format!("mantra-ui-binary-{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    let measure = dir.join("measure.json");
    let output = ui(&[
        &golden(),
        "--headless",
        "120x40",
        "--script",
        "type:plot fit,enter,tab,down,tab,right,right,char:[,resize:60x20,tick,tick,backtab,char:?,escape,palette,type:details,enter,quit",
        "--dump",
        "--measure",
        &measure.display().to_string(),
        "--theme",
        "none",
    ]);
    assert!(output.status.success(), "{}", stderr(&output));
    let dumped = stdout(&output);
    assert!(dumped.lines().count() >= 20, "{dumped}");
    let report: serde_json::Value = serde_json::from_slice(&fs::read(&measure).unwrap()).unwrap();
    assert!(report["redraws"].as_u64().unwrap() >= 5, "{report}");
    assert_eq!(
        report["idle_ticks"], 2,
        "two ticks with no feed moved nothing"
    );
    assert_eq!(
        report["terminal"]["rows"], 40,
        "the off-screen size is what was measured"
    );
    assert_eq!(report["terminal"]["columns"], 120);
    assert!(report["frames_detail"].as_array().unwrap().len() >= 5);
    assert!(report["latency_p99_us"].as_u64().is_some());
    assert!(report["mean_changed_cells"].as_f64().is_some());
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn frames_bound_a_headless_run_and_every_theme_name_renders() {
    for theme in ["auto", "dark", "light", "ascii"] {
        let output = ui(&[
            &golden(),
            "--headless",
            "80x24",
            "--frames",
            "3",
            "--theme",
            theme,
            "--dump",
        ]);
        assert!(output.status.success(), "{theme}: {}", stderr(&output));
        assert!(!stdout(&output).is_empty(), "{theme}");
    }
    // A jobs root is one more path opened; an empty one lists as invalid, not as a crash.
    let empty = std::env::temp_dir().join(format!("mantra-ui-jobs-{}", std::process::id()));
    let _ = fs::remove_dir_all(&empty);
    fs::create_dir_all(&empty).unwrap();
    let output = ui(&[
        "--jobs-root",
        &empty.display().to_string(),
        "--headless",
        "100x30",
        "--frames",
        "2",
        "--dump",
    ]);
    assert!(output.status.success(), "{}", stderr(&output));
    assert!(stdout(&output).contains("no bundle"), "{}", stdout(&output));
    let _ = fs::remove_dir_all(&empty);
}

#[test]
fn the_refusals_come_before_any_terminal_is_touched() {
    let cases: [(&[&str], &str); 5] = [
        (
            &["--theme", "sepia", "--headless", "80x24"],
            "use auto, dark, light, none or ascii",
        ),
        (
            &["--project", "/nowhere", "--headless", "80x24"],
            "no project.json",
        ),
        (&["--headless", "wide"], "WxH"),
        (&["--headless", "80x24", "--script", "fly"], "not an action"),
        (&["--frames", "1"], "not a terminal"),
    ];
    for (args, word) in cases {
        let output = ui(args);
        assert!(!output.status.success(), "{args:?}");
        assert!(
            stderr(&output).contains(word),
            "{args:?}: {}",
            stderr(&output)
        );
    }
}

#[test]
fn a_forced_panic_in_a_headless_run_is_reported_and_exits_nonzero() {
    let output = ui(&[
        &golden(),
        "--headless",
        "80x24",
        "--frames",
        "5",
        "--panic-after",
        "1",
    ]);
    assert!(!output.status.success());
    assert!(
        stderr(&output).contains("forced panic"),
        "{}",
        stderr(&output)
    );
}

#[test]
// Unix only (issue #369): the stand-in agent `tests/fixtures/fake-agent` is a shell script.
#[cfg(unix)]
fn a_headless_script_waits_for_the_agent_then_accepts_its_proposal() {
    // Issue #430 item 7: `wait-agent` holds the script until the answer is in, so `accept` finds it.
    let agent = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/fake-agent")
        .display()
        .to_string();
    let model = root().join("validation/basic/fixtures/simple_initial.model.json");
    let events = root().join("validation/basic/fixtures/simple_population.events.json");
    let output = ui(&[
        &model.display().to_string(),
        &events.display().to_string(),
        "--agent",
        &agent,
        "--headless",
        "160x50",
        "--script",
        "palette,type:@propose a fit,enter,wait-agent:30,palette,type:accept 2,enter,palette,type:agent,enter",
        "--dump",
        "--theme",
        "none",
    ]);
    assert!(output.status.success(), "{}", stderr(&output));
    let dumped = stdout(&output);
    assert!(dumped.contains("2. plot timeline"), "{dumped}");
    assert!(dumped.contains("accepted"), "{dumped}");
    // Without the wait the accept comes before any answer, and is refused.
    let output = ui(&[
        &model.display().to_string(),
        &events.display().to_string(),
        "--agent",
        &agent,
        "--headless",
        "160x50",
        "--script",
        "palette,type:@hang on,enter,palette,type:accept 1,enter",
        "--dump",
        "--theme",
        "none",
    ]);
    assert!(output.status.success(), "{}", stderr(&output));
    assert!(!stdout(&output).contains("accepted"), "{}", stdout(&output));
    // The hung agent did not outlive the workspace.
    // A killed process can stay listed until it is reaped: allow it a moment.
    let gone = (0..50).any(|_| {
        let ps = Command::new("pgrep")
            .args(["-f", "sleep 597"])
            .output()
            .unwrap();
        let running = !String::from_utf8_lossy(&ps.stdout).trim().is_empty();
        if running {
            std::thread::sleep(std::time::Duration::from_millis(100));
        }
        !running
    });
    assert!(gone, "a hung fake agent is still running");
}
