//! The real-terminal rows of `validation/tui/README.md`, driven through tmux: a pseudo-terminal
//! and a terminal emulator real users sit in. Raw mode and the alternate screen on entry and
//! exit, a SIGWINCH resize, a bracketed paste, a live progress feed that outlives the
//! workspace, and restoration after `q`, `Ctrl-C` and a forced panic. Needs `tmux` on the
//! machine and the `mantra` binary built in the same profile as `mantra-ui`
//! (`just tui-terminal` builds both in release).

use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::{Duration, Instant};

#[path = "../../support/evidence_provenance.rs"]
#[allow(dead_code)]
mod evidence_provenance;

const SOCKET: &str = "mantra-tui-terminal";
const SESSION: &str = "ui";
const COLS: u16 = 140;
const ROWS: u16 = 45;

struct Tmux;

impl Tmux {
    fn run(&self, args: &[&str]) -> String {
        let output = Command::new("tmux")
            .arg("-L")
            .arg(SOCKET)
            .args(args)
            .output()
            .expect("tmux is installed");
        if !output.status.success() {
            panic!(
                "tmux {}: {}",
                args.join(" "),
                String::from_utf8_lossy(&output.stderr)
            );
        }
        String::from_utf8_lossy(&output.stdout).into_owned()
    }

    fn start(&self) {
        let _ = Command::new("tmux")
            .args(["-L", SOCKET, "kill-server"])
            .output();
        self.run(&[
            "new-session",
            "-d",
            "-s",
            SESSION,
            "-x",
            &COLS.to_string(),
            "-y",
            &ROWS.to_string(),
            "-e",
            "TERM=xterm-256color",
            "-e",
            "LANG=en_US.UTF-8",
            "/bin/sh",
        ]);
        // The shell prompt first, so a capture after the workspace exits shows the shell again.
        self.wait_for(
            |s| !s.trim().is_empty(),
            Duration::from_secs(5),
            "a shell prompt",
        );
    }

    fn pane(&self) -> String {
        format!("{SESSION}:0")
    }

    fn send(&self, keys: &[&str]) {
        let pane = self.pane();
        let mut args = vec!["send-keys", "-t", &pane];
        args.extend(keys);
        self.run(&args);
    }

    fn type_line(&self, text: &str) {
        self.send(&["-l", text]);
        self.send(&["Enter"]);
    }

    /// A palette command from wherever focus is: `Ctrl+P` first, since a letter typed into a
    /// panel is a shortcut there (`d` detaches the artifact).
    fn command(&self, text: &str) {
        self.send(&["C-p"]);
        self.type_line(text);
    }

    fn capture(&self) -> String {
        self.run(&["capture-pane", "-t", &self.pane(), "-p"])
    }

    fn wait_for(&self, predicate: impl Fn(&str) -> bool, timeout: Duration, what: &str) -> String {
        let started = Instant::now();
        loop {
            let screen = self.capture();
            if predicate(&screen) {
                return screen;
            }
            if started.elapsed() > timeout {
                panic!("waited {timeout:?} for {what}; the screen was:\n{screen}");
            }
            std::thread::sleep(Duration::from_millis(100));
        }
    }

    fn resize(&self, cols: u16, rows: u16) {
        self.run(&[
            "resize-window",
            "-t",
            &self.pane(),
            "-x",
            &cols.to_string(),
            "-y",
            &rows.to_string(),
        ]);
    }

    /// Leaves the workspace from wherever focus is: `Esc` out of the palette, then `q`.
    fn quit(&self) {
        self.send(&["Escape", "Escape", "q"]);
    }

    fn paste(&self, text: &str) {
        self.run(&["set-buffer", text]);
        self.run(&["paste-buffer", "-p", "-t", &self.pane()]);
    }

    /// The pane's line discipline after the workspace exited: `icanon` and `echo` back on.
    fn terminal_is_restored(&self, marker: &str) -> Result<(), String> {
        self.type_line(&format!(
            "stty -a | tr ';' '\\n' | grep -E 'icanon|echo' | head -3; echo {marker}"
        ));
        let screen = self.wait_for(
            |s| s.lines().any(|l| l.trim() == marker),
            Duration::from_secs(5),
            "the stty report",
        );
        let flags: Vec<&str> = screen.split_whitespace().collect();
        let on = |flag: &str| flags.contains(&flag);
        let off = |flag: &str| flags.iter().any(|f| *f == format!("-{flag}"));
        if off("icanon") || off("echo") || !on("icanon") || !on("echo") {
            return Err(format!("raw mode left behind: {}", screen.trim()));
        }
        if screen.contains("│") || screen.contains("RUNS") {
            return Err("the alternate screen was not left".into());
        }
        Ok(())
    }

    fn version(&self) -> String {
        self.run(&["-V"]).trim().to_string()
    }

    fn stop(&self) {
        let _ = Command::new("tmux")
            .args(["-L", SOCKET, "kill-server"])
            .output();
    }
}

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .canonicalize()
        .unwrap()
}

fn binaries() -> (PathBuf, PathBuf) {
    let ui = PathBuf::from(env!("CARGO_BIN_EXE_mantra-ui"));
    let mantra = ui.with_file_name("mantra");
    assert!(
        mantra.is_file(),
        "{} is not built; `just tui-terminal` builds mantra and mantra-ui in the same profile",
        mantra.display()
    );
    (ui, mantra)
}

#[derive(serde::Serialize)]
struct Row {
    check: &'static str,
    outcome: String,
    detail: String,
}

struct Rows(Vec<Row>);

impl Rows {
    fn record(&mut self, check: &'static str, result: Result<String, String>) {
        let (outcome, detail) = match result {
            Ok(detail) => ("pass".to_string(), detail),
            Err(detail) => ("fail".to_string(), detail),
        };
        eprintln!("{check}: {outcome} ({detail})");
        self.0.push(Row {
            check,
            outcome,
            detail,
        });
    }

    fn write(&self, tmux: &Tmux) {
        let mut report = serde_json::json!({
            "schema_version": "mantra.tui-terminal-rows/v1alpha1",
            "terminal": format!("{} with TERM=xterm-256color, {COLS}x{ROWS}", tmux.version()),
            "rows": self.0,
        });
        evidence_provenance::stamp(&mut report, &root());
        let path = root().join("validation/tui/reports/terminal_rows.json");
        std::fs::write(&path, serde_json::to_vec_pretty(&report).unwrap()).unwrap();
    }
}

fn attempt(f: impl FnOnce() -> Result<String, String>) -> Result<String, String> {
    match std::panic::catch_unwind(std::panic::AssertUnwindSafe(f)) {
        Ok(result) => result,
        Err(payload) => Err(payload
            .downcast_ref::<String>()
            .cloned()
            .or_else(|| payload.downcast_ref::<&str>().map(|s| s.to_string()))
            .unwrap_or_else(|| "panicked".into())),
    }
}

#[test]
#[ignore = "on demand: run with just tui-terminal"]
fn on_demand_the_terminal_rows_hold_under_tmux() {
    let (ui, mantra) = binaries();
    let root = root();
    let golden = root.join("validation/run-bundle/golden_bundle");
    let model = root.join("fixtures/one_compartment_oral.model.json");
    let events = root.join("fixtures/one_compartment_oral.events.json");
    let tmux = Tmux;
    let mut rows = Rows(Vec::new());
    tmux.start();
    let launch = format!(
        "{} {} {} {}",
        ui.display(),
        golden.display(),
        model.display(),
        events.display()
    );

    // 1. Open artifacts; fuzzy-find and run commands from the palette.
    rows.record("open the golden bundle and a model + events pair; fuzzy-find `subject`, `plot fit`, `details`", attempt(|| {
        tmux.type_line(&launch);
        tmux.wait_for(|s| s.contains("RUNS") && s.contains("✓ completed"), Duration::from_secs(10), "the workspace");
        tmux.send(&["-l", "subj"]);
        tmux.wait_for(|s| s.contains("subject    select a subject"), Duration::from_secs(3), "the ranked suggestion");
        // Enter fills the highlighted command and waits for its argument; Enter again runs it
        // with the default (the next subject).
        tmux.send(&["Enter"]);
        tmux.wait_for(|s| s.contains("> subject "), Duration::from_secs(3), "the palette filled");
        tmux.send(&["Enter"]);
        tmux.wait_for(|s| s.contains("subject simple-01"), Duration::from_secs(3), "the subject selected");
        tmux.command("plot fit");
        tmux.wait_for(|s| s.contains("FIT TRACE"), Duration::from_secs(3), "the fit trace");
        tmux.command("details");
        tmux.send(&["Down", "Down"]);
        tmux.wait_for(|s| s.contains("DETAILS") && s.contains("LaplaceContinuous"), Duration::from_secs(3), "the details pane");
        Ok("palette, subject, fit trace and details reached".into())
    }));

    // 2. A real resize (SIGWINCH through tmux).
    rows.record(
        "Tab through the panels; resize to 60 columns and back",
        attempt(|| {
            for _ in 0..5 {
                tmux.send(&["Tab"]);
            }
            tmux.resize(60, 20);
            // One column: the focused panel alone, never two of the three side by side.
            let narrow = tmux.wait_for(
                |s| {
                    s.lines().all(|l| l.chars().count() <= 60)
                        && [
                            s.contains("RUNS"),
                            s.contains("DETAILS"),
                            s.contains("EVENTS"),
                        ]
                        .iter()
                        .filter(|p| **p)
                        .count()
                            <= 1
                },
                Duration::from_secs(5),
                "one column at 60x20",
            );
            tmux.resize(COLS, ROWS);
            tmux.wait_for(
                |s| s.contains("RUNS") && s.contains("DETAILS") && s.contains("EVENTS"),
                Duration::from_secs(5),
                "three columns again",
            );
            Ok(format!(
                "one column at 60x20 ({} rows), three at {COLS}x{ROWS}",
                narrow.lines().count()
            ))
        }),
    );

    // 3. A bracketed paste is one action.
    rows.record(
        "paste into the palette",
        attempt(|| {
            tmux.send(&["C-p"]);
            tmux.paste("subject simple-02");
            tmux.wait_for(
                |s| s.contains("> subject simple-02"),
                Duration::from_secs(3),
                "the pasted text",
            );
            tmux.send(&["Enter"]);
            tmux.wait_for(
                |s| s.contains("subject simple-02") && !s.contains("> subject simple-02"),
                Duration::from_secs(3),
                "the subject from the paste",
            );
            Ok("one paste, one command".into())
        }),
    );

    // 4. A live feed, and the job outliving the workspace: a simulation long enough to quit
    //    the workspace while it runs and to reopen its feed after it ended.
    let scratch = std::env::temp_dir().join(format!("mantra-tui-terminal-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&scratch);
    std::fs::create_dir_all(&scratch).unwrap();
    let feed = scratch.join("simulate.progress.jsonl");
    let result = scratch.join("simulation.json");
    rows.record("tail a live `simulate --progress-file`; quitting the workspace leaves the job running", attempt(|| {
        let job = format!(
            "{} simulate {} {} --replicates 8000 --seed 1 --output {} --progress on --progress-format jsonl --progress-file {} --progress-interval 250ms -v",
            mantra.display(),
            root.join("validation/large_scale/fixtures/sparse_multidose_study.model.json").display(),
            root.join("validation/large_scale/fixtures/sparse_multidose_study.events.json").display(),
            result.display(),
            feed.display()
        );
        tmux.run(&["new-window", "-d", "-t", SESSION, "-n", "job", &job]);
        let started = Instant::now();
        while !feed.exists() {
            assert!(started.elapsed() < Duration::from_secs(30), "the job never started its feed");
            std::thread::sleep(Duration::from_millis(100));
        }
        tmux.send(&["C-p"]);
        tmux.type_line(&format!("open {}", feed.display()));
        tmux.wait_for(|s| s.contains("PHASES") && s.contains("↻ running") && s.contains("simulated_subject"), Duration::from_secs(15), "the monitor on the running job");
        tmux.quit();
        tmux.wait_for(|s| !s.contains("PHASES"), Duration::from_secs(5), "the workspace gone");
        let windows = tmux.run(&["list-windows", "-t", SESSION]);
        if !windows.contains("job") {
            return Err("the job window ended with the workspace".into());
        }
        let started = Instant::now();
        while !result.exists() {
            assert!(started.elapsed() < Duration::from_secs(300), "the job did not finish in five minutes");
            std::thread::sleep(Duration::from_millis(200));
        }
        tmux.type_line(&format!("{} {}", ui.display(), feed.display()));
        let screen = tmux.wait_for(|s| s.contains("ARTIFACTS") && (s.contains("✓ completed") || s.contains("△ partial")), Duration::from_secs(15), "the finished feed");
        tmux.quit();
        tmux.wait_for(|s| !s.contains("PHASES"), Duration::from_secs(5), "the workspace gone");
        let outcome = if screen.contains("✓ completed") { "completed" } else { "partial" };
        Ok(format!("running with its simulated-subject count, still running after the workspace quit, {outcome} when reopened"))
    }));

    // 5. The terminal after `q`, after Ctrl-C and after a forced panic.
    rows.record(
        "`q`, Ctrl-C and a forced panic leave the terminal restored",
        attempt(|| {
            tmux.terminal_is_restored("STTY-AFTER-Q")?;
            tmux.type_line(&launch);
            tmux.wait_for(
                |s| s.contains("RUNS"),
                Duration::from_secs(10),
                "the workspace",
            );
            tmux.send(&["C-c"]);
            tmux.wait_for(
                |s| !s.contains("RUNS"),
                Duration::from_secs(5),
                "the workspace gone after Ctrl-C",
            );
            tmux.terminal_is_restored("STTY-AFTER-CTRL-C")?;
            tmux.type_line(&format!(
                "{} --panic-after 3 {}",
                ui.display(),
                golden.display()
            ));
            tmux.wait_for(
                |s| s.contains("forced panic"),
                Duration::from_secs(10),
                "the panic message",
            );
            tmux.terminal_is_restored("STTY-AFTER-PANIC")?;
            Ok("icanon and echo back on, the shell visible, after each".into())
        }),
    );

    rows.write(&tmux);
    tmux.stop();
    let _ = std::fs::remove_dir_all(&scratch);
    let failed: Vec<&Row> = rows.0.iter().filter(|r| r.outcome != "pass").collect();
    assert!(
        failed.is_empty(),
        "{} row(s) failed: {:?}",
        failed.len(),
        failed
            .iter()
            .map(|r| (r.check, &r.detail))
            .collect::<Vec<_>>()
    );
}
