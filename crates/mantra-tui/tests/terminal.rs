//! The real-terminal rows of `validation/tui/README.md`: the workspace in terminal emulators
//! real users sit in, driven the way each lets a program drive it.
//!
//! - tmux, on this machine: keys and a bracketed paste by `send-keys` and `paste-buffer`.
//! - tmux over ssh: the same, its shell an `ssh -t` into the remote-execution site's container
//!   (`validation/remote_execution/docker`), running the `mantra-ui` built there.
//! - kitty: its remote control (`kitten @ send-key`, `send-text`, `get-text`).
//! - iTerm2: AppleScript (`write text` sends bytes as typed; `contents` reads the screen).
//! - Terminal.app: AppleScript `do script`, which types text and then Return. Keys are sent as
//!   their control characters ahead of the Return; a row needing a key Terminal.app cannot be
//!   sent that way is recorded `not driven` with the reason, never as a pass.
//!
//! Each row is the same for every terminal: raw mode and the alternate screen on entry and
//! exit, a resize (a real SIGWINCH), a bracketed paste, a live progress feed that outlives the
//! workspace, and restoration after `q`, `Ctrl-C` and a forced panic. Needs the terminals named
//! in `MANTRA_TUI_TERMINALS` (default `tmux`), and the `mantra` binary built in the same profile
//! as `mantra-ui` (`just tui-terminal` builds both in release).

use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::{Duration, Instant};

#[path = "../../support/evidence_provenance.rs"]
#[allow(dead_code)]
mod evidence_provenance;

const COLS: u16 = 140;
const ROWS: u16 = 45;

#[derive(Clone, Copy, Debug)]
enum Key {
    Enter,
    Tab,
    Escape,
    CtrlC,
    Char(char),
}

/// Where the workspace and its inputs are, on the machine the terminal's shell runs on.
struct Site {
    ui: String,
    mantra: String,
    golden: String,
    model: String,
    events: String,
    sparse_model: String,
    sparse_events: String,
    scratch: String,
}

trait Term {
    /// The terminal as the report names it.
    fn name(&self) -> String;
    fn site(&self) -> &Site;
    /// Types `text` and Return, into the shell or the workspace.
    fn line(&self, text: &str);
    fn keys(&self, keys: &[Key]) -> Result<(), String>;
    fn paste(&self, text: &str) -> Result<(), String>;
    /// Why this terminal cannot be made to paste, asked before anything is typed.
    fn cannot_paste(&self) -> Option<String> {
        None
    }
    fn capture(&self) -> String;
    fn resize(&self, cols: u16, rows: u16) -> Result<(), String>;
    /// Runs a command at the site in the background (the job of the live-feed row).
    fn background(&self, command: &str);
    fn exists(&self, path: &str) -> bool;
    fn stop(&self);
}

fn wait_for(
    term: &dyn Term,
    predicate: impl Fn(&str) -> bool,
    timeout: Duration,
    what: &str,
) -> Result<String, String> {
    let started = Instant::now();
    loop {
        let screen = term.capture();
        if predicate(&screen) {
            return Ok(screen);
        }
        if started.elapsed() > timeout {
            return Err(format!(
                "waited {timeout:?} for {what}; the screen was:\n{}",
                screen.lines().take(12).collect::<Vec<_>>().join("\n")
            ));
        }
        std::thread::sleep(Duration::from_millis(150));
    }
}

fn run(program: &str, args: &[&str]) -> Result<String, String> {
    let output = Command::new(program)
        .args(args)
        .output()
        .map_err(|e| format!("{program}: {e}"))?;
    if !output.status.success() {
        return Err(format!(
            "{program} {}: {}",
            args.join(" "),
            String::from_utf8_lossy(&output.stderr).trim()
        ));
    }
    Ok(String::from_utf8_lossy(&output.stdout).into_owned())
}

// ---------------------------------------------------------------- tmux (here, or over ssh)

struct Tmux {
    socket: String,
    site: Site,
    /// The ssh argument vector of the remote shell, or none for this machine's.
    ssh: Option<Vec<String>>,
}

impl Tmux {
    fn tmux(&self, args: &[&str]) -> Result<String, String> {
        let mut all = vec!["-L", self.socket.as_str()];
        all.extend_from_slice(args);
        run("tmux", &all)
    }

    fn start(socket: &str, site: Site, ssh: Option<Vec<String>>) -> Result<Self, String> {
        let term = Self {
            socket: socket.into(),
            site,
            ssh,
        };
        let _ = term.tmux(&["kill-server"]);
        let shell = match &term.ssh {
            Some(argv) => format!("{} -t /bin/sh", argv.join(" ")),
            None => "/bin/sh".into(),
        };
        term.tmux(&[
            "new-session",
            "-d",
            "-s",
            "ui",
            "-x",
            &COLS.to_string(),
            "-y",
            &ROWS.to_string(),
            "-e",
            "TERM=xterm-256color",
            "-e",
            "LANG=en_US.UTF-8",
            &shell,
        ])?;
        wait_for(
            &term,
            |s| !s.trim().is_empty(),
            Duration::from_secs(15),
            "a shell prompt",
        )?;
        if term.ssh.is_some() {
            term.line("export LANG=en_US.UTF-8 TERM=xterm-256color");
        }
        Ok(term)
    }
}

impl Term for Tmux {
    fn name(&self) -> String {
        let version = self.tmux(&["-V"]).unwrap_or_default().trim().to_string();
        match &self.ssh {
            Some(_) => format!(
                "{version} over ssh to the remote-execution site (Linux), TERM=xterm-256color"
            ),
            None => format!("{version} with TERM=xterm-256color"),
        }
    }
    fn site(&self) -> &Site {
        &self.site
    }
    fn line(&self, text: &str) {
        let _ = self.tmux(&["send-keys", "-t", "ui:0", "-l", text]);
        let _ = self.tmux(&["send-keys", "-t", "ui:0", "Enter"]);
    }
    fn keys(&self, keys: &[Key]) -> Result<(), String> {
        for key in keys {
            let name = match key {
                Key::Enter => "Enter".to_string(),
                Key::Tab => "Tab".into(),
                Key::Escape => "Escape".into(),
                Key::CtrlC => "C-c".into(),
                Key::Char(c) => c.to_string(),
            };
            self.tmux(&["send-keys", "-t", "ui:0", &name])?;
        }
        Ok(())
    }
    fn paste(&self, text: &str) -> Result<(), String> {
        self.tmux(&["set-buffer", text])?;
        self.tmux(&["paste-buffer", "-p", "-t", "ui:0"]).map(|_| ())
    }
    fn capture(&self) -> String {
        self.tmux(&["capture-pane", "-t", "ui:0", "-p"])
            .unwrap_or_default()
    }
    fn resize(&self, cols: u16, rows: u16) -> Result<(), String> {
        self.tmux(&[
            "resize-window",
            "-t",
            "ui:0",
            "-x",
            &cols.to_string(),
            "-y",
            &rows.to_string(),
        ])
        .map(|_| ())
    }
    fn background(&self, command: &str) {
        match &self.ssh {
            Some(argv) => {
                let mut args: Vec<&str> = argv[1..].iter().map(String::as_str).collect();
                let wrapped = format!("nohup sh -c '{command}' > /dev/null 2>&1 &");
                args.push(&wrapped);
                let _ = run(&argv[0], &args);
            }
            None => {
                let _ = Command::new("sh").arg("-c").arg(command).spawn();
            }
        }
    }
    fn exists(&self, path: &str) -> bool {
        match &self.ssh {
            Some(argv) => {
                let mut args: Vec<&str> = argv[1..].iter().map(String::as_str).collect();
                let test = format!("test -e {path}");
                args.push(&test);
                Command::new(&argv[0])
                    .args(&args)
                    .status()
                    .is_ok_and(|s| s.success())
            }
            None => Path::new(path).exists(),
        }
    }
    fn stop(&self) {
        let _ = self.tmux(&["kill-server"]);
    }
}

// ---------------------------------------------------------------- kitty

struct Kitty {
    socket: String,
    site: Site,
    /// The kitty process this harness started: closing its window leaves it running (and
    /// holding its memory), so `stop` ends it.
    pid: u32,
}

impl Kitty {
    fn start(site: Site) -> Result<Self, String> {
        let socket = format!("/tmp/mantra-tui-kitty-{}.sock", std::process::id());
        let _ = std::fs::remove_file(&socket);
        let pid = Command::new("/Applications/kitty.app/Contents/MacOS/kitty")
            .args([
                "--single-instance=no",
                "-o",
                "allow_remote_control=yes",
                "-o",
                "confirm_os_window_close=0",
                "-o",
                &format!("initial_window_width={COLS}c"),
                "-o",
                &format!("initial_window_height={ROWS}c"),
                "-o",
                "remember_window_size=no",
                "--listen-on",
                &format!("unix:{socket}"),
                "--title",
                "mantra-ui-terminal-rows",
                "env",
                "TERM=xterm-kitty",
                "LANG=en_US.UTF-8",
                "/bin/sh",
            ])
            .spawn()
            .map_err(|e| format!("kitty: {e}"))?
            .id();
        let term = Self { socket, site, pid };
        // A terminal whose shell never answers is closed here: nothing else would close it.
        if let Err(error) = wait_for(
            &term,
            |s| !s.trim().is_empty(),
            Duration::from_secs(20),
            "kitty's shell",
        ) {
            term.stop();
            return Err(error);
        }
        Ok(term)
    }

    fn kitten(&self, args: &[&str]) -> Result<String, String> {
        let to = format!("unix:{}", self.socket);
        let mut all = vec!["@", "--to", to.as_str()];
        all.extend_from_slice(args);
        run("kitten", &all)
    }
}

impl Term for Kitty {
    fn name(&self) -> String {
        format!(
            "{} with TERM=xterm-kitty",
            run("kitty", &["--version"])
                .unwrap_or_default()
                .split(" created")
                .next()
                .unwrap_or("kitty")
                .trim()
        )
    }
    fn site(&self) -> &Site {
        &self.site
    }
    fn line(&self, text: &str) {
        let _ = self.kitten(&["send-text", "--", &format!("{text}\r")]);
    }
    fn keys(&self, keys: &[Key]) -> Result<(), String> {
        for key in keys {
            let name = match key {
                Key::Enter => "enter".to_string(),
                Key::Tab => "tab".into(),
                Key::Escape => "escape".into(),
                Key::CtrlC => "ctrl+c".into(),
                Key::Char(c) => c.to_string(),
            };
            self.kitten(&["send-key", &name])?;
        }
        Ok(())
    }
    fn paste(&self, text: &str) -> Result<(), String> {
        self.kitten(&["send-text", "--bracketed-paste", "enable", "--", text])
            .map(|_| ())
    }
    fn capture(&self) -> String {
        self.kitten(&["get-text", "--extent", "screen"])
            .unwrap_or_default()
    }
    fn resize(&self, cols: u16, rows: u16) -> Result<(), String> {
        self.kitten(&[
            "resize-os-window",
            "--unit",
            "cells",
            "--width",
            &cols.to_string(),
            "--height",
            &rows.to_string(),
        ])
        .map(|_| ())
    }
    fn background(&self, command: &str) {
        let _ = Command::new("sh").arg("-c").arg(command).spawn();
    }
    fn exists(&self, path: &str) -> bool {
        Path::new(path).exists()
    }
    fn stop(&self) {
        let _ = self.kitten(&["close-window"]);
        let _ = Command::new("kill").arg(self.pid.to_string()).status();
        let _ = std::fs::remove_file(&self.socket);
    }
}

// ---------------------------------------------------------------- iTerm2 and Terminal.app

fn osascript(script: &str) -> Result<String, String> {
    run("osascript", &["-e", script])
}

/// An AppleScript string literal of `text`, control characters spelled out.
fn applescript_text(text: &str) -> String {
    let mut parts = Vec::new();
    let mut plain = String::new();
    for c in text.chars() {
        if (c as u32) < 32 || c == '"' || c == '\\' {
            if !plain.is_empty() {
                parts.push(format!("\"{plain}\""));
                plain.clear();
            }
            parts.push(format!("(ASCII character {})", c as u32));
        } else {
            plain.push(c);
        }
    }
    if !plain.is_empty() || parts.is_empty() {
        parts.push(format!("\"{plain}\""));
    }
    parts.join(" & ")
}

fn key_bytes(key: Key) -> &'static str {
    match key {
        Key::Enter => "\r",
        Key::Tab => "\t",
        Key::Escape => "\u{1b}",
        Key::CtrlC => "\u{3}",
        Key::Char('q') => "q",
        Key::Char(_) => "",
    }
}

struct ITerm {
    site: Site,
    /// The window this harness made, by id: never the window that happens to be current.
    window: String,
}

impl ITerm {
    fn start(site: Site) -> Result<Self, String> {
        let window = osascript(&format!(
            "tell application \"iTerm\"\n set w to (create window with default profile command \"/usr/bin/env TERM=xterm-256color LANG=en_US.UTF-8 /bin/sh\")\n tell current session of w\n  set columns to {COLS}\n  set rows to {ROWS}\n end tell\n return id of w\nend tell"
        ))?
        .trim()
        .to_string();
        let term = Self { site, window };
        // A terminal whose shell never answers is closed here: nothing else would close it.
        if let Err(error) = wait_for(
            &term,
            |s| !s.trim().is_empty(),
            Duration::from_secs(20),
            "iTerm2's shell",
        ) {
            term.stop();
            return Err(error);
        }
        Ok(term)
    }

    fn session(&self) -> String {
        format!("current session of (window id {})", self.window)
    }

    fn write(&self, bytes: &str, newline: bool) -> Result<(), String> {
        osascript(&format!(
            "tell application \"iTerm\" to tell {} to write text {} newline {}",
            self.session(),
            applescript_text(bytes),
            if newline { "YES" } else { "NO" }
        ))
        .map(|_| ())
    }
}

impl Term for ITerm {
    fn name(&self) -> String {
        format!(
            "iTerm2 {} with TERM=xterm-256color",
            osascript("tell application \"iTerm\" to version")
                .unwrap_or_default()
                .trim()
        )
    }
    fn site(&self) -> &Site {
        &self.site
    }
    fn line(&self, text: &str) {
        let _ = self.write(text, true);
    }
    fn keys(&self, keys: &[Key]) -> Result<(), String> {
        for key in keys {
            self.write(key_bytes(*key), false)?;
            std::thread::sleep(Duration::from_millis(60));
        }
        Ok(())
    }
    fn paste(&self, text: &str) -> Result<(), String> {
        // What a terminal sends for a paste when the program asked for bracketed paste.
        self.write(&format!("\u{1b}[200~{text}\u{1b}[201~"), false)
    }
    /// `contents` is the scrollback and the screen, each line ended by a newline: the screen is
    /// its last `rows` lines once the newline `osascript` adds after it is gone.
    fn capture(&self) -> String {
        let text = osascript(&format!(
            "tell application \"iTerm\" to tell {}\n return (rows as string) & linefeed & contents\nend tell",
            self.session()
        ))
        .unwrap_or_default();
        let text = text.strip_suffix('\n').unwrap_or(&text);
        let mut lines = text.lines();
        let rows: usize = lines
            .next()
            .and_then(|r| r.trim().parse().ok())
            .unwrap_or(ROWS as usize);
        let lines: Vec<&str> = lines.collect();
        lines[lines.len().saturating_sub(rows)..].join("\n")
    }
    fn resize(&self, cols: u16, rows: u16) -> Result<(), String> {
        osascript(&format!(
            "tell application \"iTerm\" to tell {}\n set columns to {cols}\n set rows to {rows}\nend tell",
            self.session()
        ))
        .map(|_| ())
    }
    fn background(&self, command: &str) {
        let _ = Command::new("sh").arg("-c").arg(command).spawn();
    }
    fn exists(&self, path: &str) -> bool {
        Path::new(path).exists()
    }
    fn stop(&self) {
        let _ = osascript(&format!(
            "tell application \"iTerm\" to close (window id {})",
            self.window
        ));
    }
}

struct TerminalApp {
    site: Site,
}

impl TerminalApp {
    fn start(site: Site) -> Result<Self, String> {
        osascript(&format!(
            "tell application \"Terminal\"\n set t to do script \"export TERM=xterm-256color LANG=en_US.UTF-8; exec /bin/sh\"\n set number of columns of t to {COLS}\n set number of rows of t to {ROWS}\n set custom title of t to \"mantra-ui-terminal-rows\"\nend tell"
        ))?;
        let term = Self { site };
        // A terminal whose shell never answers is closed here: nothing else would close it.
        if let Err(error) = wait_for(
            &term,
            |s| !s.trim().is_empty(),
            Duration::from_secs(20),
            "Terminal.app's shell",
        ) {
            term.stop();
            return Err(error);
        }
        Ok(term)
    }

    const TAB: &'static str = "(first tab of (first window whose custom title of selected tab is \"mantra-ui-terminal-rows\"))";

    fn type_with_return(&self, text: &str) -> Result<(), String> {
        osascript(&format!(
            "tell application \"Terminal\" to do script {} in {}",
            applescript_text(text),
            Self::TAB
        ))
        .map(|_| ())
    }
}

impl Term for TerminalApp {
    fn name(&self) -> String {
        format!(
            "Terminal.app {} with TERM=xterm-256color",
            osascript("tell application \"Terminal\" to version")
                .unwrap_or_default()
                .trim()
        )
    }
    fn site(&self) -> &Site {
        &self.site
    }
    fn line(&self, text: &str) {
        let _ = self.type_with_return(text);
    }
    /// `do script` types its text and then Return: a key is sent as its control character, and
    /// the Return after it is a second key. Only keys whose trailing Return does nothing where
    /// they land are sent; any other is not driven.
    fn keys(&self, keys: &[Key]) -> Result<(), String> {
        for key in keys {
            match key {
                Key::Enter => self.type_with_return("")?,
                Key::CtrlC => self.type_with_return(key_bytes(*key))?,
                other => {
                    return Err(format!(
                        "not driven: Terminal.app's scripting types Return after every text, and {other:?} followed by Return is not that key alone; System Events keystrokes need the Accessibility permission, which this session does not have"
                    ))
                }
            }
        }
        Ok(())
    }
    fn paste(&self, _text: &str) -> Result<(), String> {
        Err(self.cannot_paste().unwrap_or_default())
    }
    fn cannot_paste(&self) -> Option<String> {
        Some("not driven: Terminal.app's scripting cannot paste without the Accessibility permission".into())
    }
    fn capture(&self) -> String {
        osascript(&format!(
            "tell application \"Terminal\" to get contents of {}",
            Self::TAB
        ))
        .unwrap_or_default()
    }
    fn resize(&self, cols: u16, rows: u16) -> Result<(), String> {
        osascript(&format!(
            "tell application \"Terminal\"\n set number of columns of {tab} to {cols}\n set number of rows of {tab} to {rows}\nend tell",
            tab = Self::TAB
        ))
        .map(|_| ())
    }
    fn background(&self, command: &str) {
        let _ = Command::new("sh").arg("-c").arg(command).spawn();
    }
    fn exists(&self, path: &str) -> bool {
        Path::new(path).exists()
    }
    fn stop(&self) {
        let _ = osascript(
            "tell application \"Terminal\" to close (first window whose custom title of selected tab is \"mantra-ui-terminal-rows\") saving no",
        );
    }
}

// ---------------------------------------------------------------- the rows

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .canonicalize()
        .unwrap()
}

fn local_site() -> Site {
    let ui = PathBuf::from(env!("CARGO_BIN_EXE_mantra-ui"));
    let mantra = ui.with_file_name("mantra");
    assert!(
        mantra.is_file(),
        "{} is not built; `just tui-terminal` builds mantra and mantra-ui in the same profile",
        mantra.display()
    );
    let root = root();
    let scratch = std::env::temp_dir().join(format!("mantra-tui-terminal-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&scratch);
    std::fs::create_dir_all(&scratch).unwrap();
    let s = |p: PathBuf| p.display().to_string();
    Site {
        ui: s(ui),
        mantra: s(mantra),
        golden: s(root.join("validation/run-bundle/golden_bundle")),
        model: s(root.join("fixtures/one_compartment_oral.model.json")),
        events: s(root.join("fixtures/one_compartment_oral.events.json")),
        sparse_model: s(
            root.join("validation/large_scale/fixtures/sparse_multidose_study_initial.model.json")
        ),
        sparse_events: s(
            root.join("validation/large_scale/fixtures/sparse_multidose_study.events.json")
        ),
        scratch: s(scratch),
    }
}

#[derive(serde::Serialize)]
struct Row {
    check: &'static str,
    outcome: String,
    detail: String,
}

fn row(check: &'static str, result: Result<String, String>) -> Row {
    let (outcome, detail) = match result {
        Ok(detail) => ("pass".to_string(), detail),
        Err(detail) if detail.starts_with("not driven") => ("not driven".to_string(), detail),
        Err(detail) => ("fail".to_string(), detail),
    };
    eprintln!("{check}: {outcome} ({detail})");
    Row {
        check,
        outcome,
        detail,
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

/// The terminal's line discipline after the workspace exited: `icanon` and `echo` back on.
fn restored(term: &dyn Term, marker: &str) -> Result<(), String> {
    term.line(&format!(
        "stty -a | tr ';' '\\n' | grep -E 'icanon|echo' | head -3; echo {marker}"
    ));
    let screen = wait_for(
        term,
        |s| s.lines().any(|l| l.trim() == marker),
        Duration::from_secs(10),
        "the stty report",
    )?;
    let flags: Vec<&str> = screen.split_whitespace().collect();
    let off = |flag: &str| flags.iter().any(|f| *f == format!("-{flag}"));
    if off("icanon") || off("echo") || !flags.contains(&"icanon") || !flags.contains(&"echo") {
        return Err(format!("raw mode left behind: {}", screen.trim()));
    }
    if screen.contains("RUNS") {
        return Err("the alternate screen was not left".into());
    }
    Ok(())
}

/// Leaves no workspace open, so every row starts at the shell and opens what it needs: a row
/// that failed or could not be driven never decides what the next one sees.
fn recover(term: &dyn Term) {
    let open = |s: &str| s.contains("RUNS") || s.contains("PHASES");
    if open(&term.capture()) {
        let _ = term.keys(&[Key::CtrlC]);
        let _ = wait_for(
            term,
            |s| !open(s),
            Duration::from_secs(10),
            "the workspace gone",
        );
    }
}

fn rows_for(term: &dyn Term) -> Vec<Row> {
    let site = term.site();
    let launch = format!("{} {} {} {}", site.ui, site.golden, site.model, site.events);
    let mut rows = Vec::new();
    // A fresh workspace focuses its palette, so a row types its first command straight in.
    let open = || -> Result<String, String> {
        term.line(&launch);
        wait_for(
            term,
            |s| s.contains("RUNS") && s.contains("completed"),
            Duration::from_secs(20),
            "the workspace",
        )
    };

    recover(term);
    rows.push(row("open the golden bundle and a model + events pair; fuzzy-find `subject`, `plot fit`, `details`", attempt(|| {
        open()?;
        // The palette is focused at start: a typed command and Return run it.
        term.line("subject");
        wait_for(term, |s| s.contains("> subject ") || s.contains("subject simple-01"), Duration::from_secs(5), "the palette filled")?;
        if !term.capture().contains("subject simple-01") {
            term.keys(&[Key::Enter])?;
        }
        wait_for(term, |s| s.contains("subject simple-01"), Duration::from_secs(5), "the subject selected")?;
        term.line("plot fit");
        wait_for(term, |s| s.contains("FIT TRACE"), Duration::from_secs(5), "the fit trace")?;
        term.line("details");
        wait_for(term, |s| s.contains("DETAILS") && s.contains("LaplaceContinuous"), Duration::from_secs(5), "the details pane")?;
        Ok("palette, subject, fit trace and details reached".into())
    })));

    recover(term);
    rows.push(row(
        "Tab through the panels; resize to 60 columns and back",
        attempt(|| {
            open()?;
            // Tab moves focus first where the terminal can send it; the resize is the row.
            let _ = term.keys(&[Key::Tab, Key::Tab]);
            term.resize(60, 20)?;
            let narrow = wait_for(
                term,
                |s| {
                    let wide = s.lines().any(|l| l.trim_end().chars().count() > 60);
                    // Drawn, not a blank screen caught mid-redraw: most of the 20 rows in use.
                    let drawn = s.lines().filter(|l| !l.trim().is_empty()).count() >= 15;
                    drawn
                        && !wide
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
                Duration::from_secs(10),
                "one column at 60x20",
            )?;
            term.resize(COLS, ROWS)?;
            wait_for(
                term,
                |s| s.contains("RUNS") && s.contains("DETAILS") && s.contains("EVENTS"),
                Duration::from_secs(10),
                "three columns again",
            )?;
            Ok(format!(
                "one column at 60x20 ({} rows), three at {COLS}x{ROWS}",
                narrow.lines().filter(|l| !l.trim().is_empty()).count()
            ))
        }),
    ));

    recover(term);
    rows.push(row(
        "paste into the palette",
        attempt(|| {
            // Asked before the workspace opens, so a terminal that cannot paste leaves no
            // workspace behind.
            if let Some(reason) = term.cannot_paste() {
                return Err(reason);
            }
            open()?;
            term.paste("subject simple-02")?;
            wait_for(
                term,
                |s| s.contains("> subject simple-02"),
                Duration::from_secs(5),
                "the pasted text",
            )?;
            term.keys(&[Key::Enter])?;
            wait_for(
                term,
                |s| s.contains("subject simple-02") && !s.contains("> subject simple-02"),
                Duration::from_secs(5),
                "the subject from the paste",
            )?;
            Ok("one paste, one command".into())
        }),
    ));

    recover(term);
    rows.push(row("tail a live `fit --progress-file`; quitting the workspace leaves the job running", attempt(|| {
        let feed = format!("{}/fit.progress.jsonl", site.scratch);
        let result = format!("{}/fit.json", site.scratch);
        // About 16 s on one thread in 250 MB: long enough to be seen running and to outlive the
        // workspace, small enough for a site with little memory. (8000 replicates of `simulate`
        // took 14 GB, and the 8 GB site killed it.)
        term.background(&format!(
            "{} fit {} {} --threads 1 --output {result} --progress on --progress-format jsonl --progress-file {feed} --progress-interval 250ms -v",
            site.mantra, site.sparse_model, site.sparse_events
        ));
        let started = Instant::now();
        while !term.exists(&feed) {
            if started.elapsed() > Duration::from_secs(60) {
                return Err("the job never started its feed".into());
            }
            std::thread::sleep(Duration::from_millis(200));
        }
        open()?;
        term.line(&format!("open {feed}"));
        wait_for(term, |s| s.contains("PHASES") && s.contains("running") && s.contains("FIT TRACE"), Duration::from_secs(20), "the monitor on the running job")?;
        term.keys(&[Key::CtrlC])?;
        wait_for(term, |s| !s.contains("PHASES"), Duration::from_secs(10), "the workspace gone")?;
        if term.exists(&result) {
            return Err("the job had already finished: the row did not see it outlive the workspace".into());
        }
        let started = Instant::now();
        while !term.exists(&result) {
            if started.elapsed() > Duration::from_secs(600) {
                return Err("the job did not finish in ten minutes after the workspace quit".into());
            }
            std::thread::sleep(Duration::from_millis(500));
        }
        term.line(&format!("{} {feed}", site.ui));
        let screen = wait_for(term, |s| s.contains("ARTIFACTS") && (s.contains("completed") || s.contains("partial")), Duration::from_secs(20), "the finished feed")?;
        term.keys(&[Key::CtrlC])?;
        wait_for(term, |s| !s.contains("PHASES"), Duration::from_secs(10), "the workspace gone")?;
        let outcome = if screen.contains("completed") { "completed" } else { "partial" };
        Ok(format!("running with its fit trace, still running after the workspace quit, {outcome} when reopened"))
    })));

    recover(term);
    rows.push(row(
        "`q`, Ctrl-C and a forced panic leave the terminal restored",
        attempt(|| {
            open()?;
            // `q` quits from a panel; the palette is focused at start, so leave it first. Escape
            // goes alone, then a pause, as a person types it: an Escape and a `q` that arrive in
            // one read (over ssh) are Alt-q to any terminal program. A terminal that cannot send
            // Escape alone quits by the palette's `quit` instead.
            if term.keys(&[Key::Escape]).is_ok() {
                std::thread::sleep(Duration::from_millis(500));
                term.keys(&[Key::Char('q')])?;
            } else {
                term.line("quit");
            }
            wait_for(
                term,
                |s| !s.contains("RUNS"),
                Duration::from_secs(10),
                "the workspace gone after q",
            )?;
            restored(term, "STTY-AFTER-Q")?;
            term.line(&launch);
            wait_for(
                term,
                |s| s.contains("RUNS"),
                Duration::from_secs(20),
                "the workspace",
            )?;
            term.keys(&[Key::CtrlC])?;
            wait_for(
                term,
                |s| !s.contains("RUNS"),
                Duration::from_secs(10),
                "the workspace gone after Ctrl-C",
            )?;
            restored(term, "STTY-AFTER-CTRL-C")?;
            term.line(&format!("{} --panic-after 3 {}", site.ui, site.golden));
            wait_for(
                term,
                |s| s.contains("forced panic"),
                Duration::from_secs(20),
                "the panic message",
            )?;
            restored(term, "STTY-AFTER-PANIC")?;
            Ok("icanon and echo back on, the shell visible, after each".into())
        }),
    ));
    rows
}

/// The terminals to try (`MANTRA_TUI_TERMINALS`, comma separated: `tmux`, `kitty`, `iterm2`,
/// `terminal-app`, `tmux-ssh` with `MANTRA_TUI_SSH` the ssh argument vector and
/// `MANTRA_TUI_SSH_ROOT` where the site holds the inputs).
#[test]
#[ignore = "on demand: run with just tui-terminal"]
fn on_demand_the_terminal_rows_hold_in_each_terminal() {
    let wanted = std::env::var("MANTRA_TUI_TERMINALS").unwrap_or_else(|_| "tmux".into());
    let mut terminals = Vec::new();
    let mut failed = Vec::new();
    for kind in wanted.split(',').map(str::trim).filter(|k| !k.is_empty()) {
        let started: Result<Box<dyn Term>, String> = match kind {
            "tmux" => Tmux::start("mantra-tui-terminal", local_site(), None)
                .map(|t| Box::new(t) as Box<dyn Term>),
            "kitty" => Kitty::start(local_site()).map(|t| Box::new(t) as Box<dyn Term>),
            "iterm2" => ITerm::start(local_site()).map(|t| Box::new(t) as Box<dyn Term>),
            "terminal-app" => {
                TerminalApp::start(local_site()).map(|t| Box::new(t) as Box<dyn Term>)
            }
            "tmux-ssh" => {
                let argv: Vec<String> = std::env::var("MANTRA_TUI_SSH")
                    .expect("MANTRA_TUI_SSH: the ssh argument vector")
                    .split_whitespace()
                    .map(str::to_string)
                    .collect();
                let at = std::env::var("MANTRA_TUI_SSH_ROOT").expect("MANTRA_TUI_SSH_ROOT");
                let site = Site {
                    ui: "/opt/mantra/bin/mantra-ui".into(),
                    mantra: "/opt/mantra/bin/mantra".into(),
                    golden: format!("{at}/golden_bundle"),
                    model: format!("{at}/one_compartment_oral.model.json"),
                    events: format!("{at}/one_compartment_oral.events.json"),
                    sparse_model: format!("{at}/sparse_multidose_study_initial.model.json"),
                    sparse_events: format!("{at}/sparse_multidose_study.events.json"),
                    scratch: format!("{at}/scratch"),
                };
                Tmux::start("mantra-tui-terminal-ssh", site, Some(argv))
                    .map(|t| Box::new(t) as Box<dyn Term>)
            }
            other => Err(format!("unknown terminal {other}")),
        };
        let term = match started {
            Ok(term) => term,
            Err(error) => {
                failed.push(format!("{kind}: {error}"));
                terminals.push(serde_json::json!({"terminal": kind, "rows": [], "error": error}));
                continue;
            }
        };
        let rows = rows_for(term.as_ref());
        failed.extend(
            rows.iter()
                .filter(|r| r.outcome == "fail")
                .map(|r| format!("{kind}: {} ({})", r.check, r.detail)),
        );
        terminals.push(serde_json::json!({"terminal": term.name(), "size": format!("{COLS}x{ROWS}"), "rows": rows}));
        term.stop();
        // What the rows wrote here; a site's scratch goes with its container.
        if kind != "tmux-ssh" {
            let _ = std::fs::remove_dir_all(&term.site().scratch);
        }
    }
    let mut report = serde_json::json!({
        "schema_version": "mantra.tui-terminal-rows/v1alpha2",
        "terminals": terminals,
    });
    evidence_provenance::stamp(&mut report, &root());
    let path = root().join("validation/tui/reports/terminal_rows.json");
    let mut text = serde_json::to_string_pretty(&report).unwrap();
    text.push('\n');
    std::fs::write(&path, text).unwrap();
    assert!(
        failed.is_empty(),
        "{} row(s) failed: {failed:#?}",
        failed.len()
    );
}
