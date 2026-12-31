//! The `mantra-ui` binary: owns the terminal, polls input on its own thread of control, and
//! redraws only when the workspace changed. `mantra ui ...` execs this.

use anyhow::{Context, Result};
use clap::Parser;
use crossterm::event::{
    self, DisableBracketedPaste, DisableMouseCapture, EnableBracketedPaste, EnableMouseCapture,
};
use crossterm::execute;
use crossterm::terminal::{
    disable_raw_mode, enable_raw_mode, EnterAlternateScreen, LeaveAlternateScreen,
};
use mantra_tui::action::Action;
use mantra_tui::measure::{Measure, Stopwatch};
use mantra_tui::theme::{ColorDepth, Theme};
use mantra_tui::App;
use ratatui::backend::{Backend, CrosstermBackend, TestBackend};
use ratatui::Terminal;
use std::io::{self, IsTerminal, Write};
use std::path::PathBuf;
use std::time::Duration;

/// The terminal workspace over MANTRA's artifacts (issue #189).
#[derive(Debug, Parser)]
#[command(name = "mantra-ui", version)]
struct Args {
    /// A run bundle, a model file followed by its events file, a fit, simulation or
    /// diagnostics output (`--output`), a progress stream (`.jsonl`), a job directory, or a
    /// directory of bundles and jobs.
    paths: Vec<PathBuf>,
    /// A project (issue #274): every run record opens as the bundle it materializes to, read
    /// from the store, and its `jobs/` is opened and monitored (issue #290).
    #[arg(long)]
    project: Option<PathBuf>,
    /// Where one-off job records are; opened and monitored. Without it, `jobs` in the palette
    /// opens `MANTRA_JOBS_ROOT` or the user's state directory (`docs/job-contract.md`).
    #[arg(long)]
    jobs_root: Option<PathBuf>,
    /// `auto`, `dark`, `light`, `none` (no colour) or `ascii` (no colour, no Unicode glyphs).
    #[arg(long, default_value = "auto")]
    theme: String,
    /// Write per-frame measurements to this JSON file at exit.
    #[arg(long)]
    measure: Option<PathBuf>,
    /// Actions to perform instead of reading the keyboard, comma separated
    /// (`tab,down,down,char:n,resize:40x12`).
    #[arg(long)]
    script: Option<String>,
    /// Exit after this many frames; off-screen, a tick that moves nothing counts as one, so the
    /// run ends with no feed to drive it.
    #[arg(long)]
    frames: Option<usize>,
    /// Render off-screen at this size (`120x40`) instead of on the terminal: for measurements
    /// and smoke runs where there is no terminal.
    #[arg(long)]
    headless: Option<String>,
    /// With `--headless`: print the last frame as text on stdout when the run ends.
    #[arg(long)]
    dump: bool,
    /// Panic after this many frames: exercises the panic hook's terminal restoration (the
    /// terminal harness, `tests/terminal.rs`).
    #[arg(long, hide = true)]
    panic_after: Option<usize>,
    /// Leave the mouse to the terminal: no click or wheel is read, and text is selected as in
    /// any program. `mouse on` in the palette turns it on.
    #[arg(long)]
    no_mouse: bool,
    /// A coding agent behind the palette (`@TEXT`): a command that reads a
    /// `mantra.ui-agent-request/v1alpha2` on stdin and answers with proposed commands, which run
    /// only when accepted. Also `MANTRA_UI_AGENT`; none by default.
    #[arg(long)]
    agent: Option<String>,
}

/// Puts the terminal back however the program leaves: on drop, and from the panic hook first.
struct TerminalGuard;

impl TerminalGuard {
    fn enter(mouse: bool) -> Result<Self> {
        enable_raw_mode().context("raw mode")?;
        let mut stdout = io::stdout();
        execute!(stdout, EnterAlternateScreen, EnableBracketedPaste).context("alternate screen")?;
        if mouse {
            execute!(stdout, EnableMouseCapture).context("mouse capture")?;
        }
        let previous = std::panic::take_hook();
        std::panic::set_hook(Box::new(move |info| {
            restore_terminal();
            previous(info);
        }));
        Ok(Self)
    }
}

/// Restoration runs once: the panic hook and the guard's drop both reach here during an unwind,
/// and a second `LeaveAlternateScreen` on the main screen restores the cursor to where it was
/// saved on entry, which puts the shell's next output over the panic message.
static RESTORED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

fn restore_terminal() {
    if RESTORED.swap(true, std::sync::atomic::Ordering::SeqCst) {
        return;
    }
    let _ = disable_raw_mode();
    let mut stdout = io::stdout();
    // Switched off whether or not it was on: a terminal left reporting the mouse types escape
    // sequences into the shell.
    let _ = execute!(
        stdout,
        DisableMouseCapture,
        DisableBracketedPaste,
        LeaveAlternateScreen
    );
    let _ = stdout.flush();
}

impl Drop for TerminalGuard {
    fn drop(&mut self) {
        restore_terminal();
    }
}

fn theme_from(name: &str) -> Result<Theme> {
    Ok(match name {
        "auto" => Theme::detect(&|key| std::env::var(key).ok()),
        "dark" | "light" => Theme::full(),
        "none" => Theme::plain(),
        "ascii" => Theme {
            depth: ColorDepth::None,
            glyphs: false,
        },
        other => anyhow::bail!("--theme {other}: use auto, dark, light, none or ascii"),
    })
}

fn main() -> Result<()> {
    let args = Args::parse();
    let theme = theme_from(&args.theme)?;
    let mut paths = args.paths.clone();
    // A jobs root not made yet is where submissions will go, not an artifact that failed.
    if let Some(root) = args.jobs_root.as_ref().filter(|r| r.exists()) {
        paths.push(root.clone());
    }
    if let Some(project) = &args.project {
        anyhow::ensure!(
            project.join("project.json").is_file(),
            "--project {}: no project.json there",
            project.display()
        );
        paths.push(project.clone());
    }
    let script: Vec<Action> = match &args.script {
        Some(text) => text
            .split(',')
            .filter(|s| !s.trim().is_empty())
            .map(|name| {
                Action::parse(name.trim())
                    .with_context(|| format!("--script: `{name}` is not an action"))
            })
            .collect::<Result<_>>()?,
        None => Vec::new(),
    };
    let frames = args.frames;
    if args.headless.is_none() && !paths.is_empty() && io::stderr().is_terminal() {
        // Reading comes before the screen: said on the terminal the screen then covers.
        eprint!("mantra ui: reading {} path(s) ...\r", paths.len());
    }
    let mut app = App::open(paths.clone(), theme);
    app.jobs_root = args.jobs_root.clone();
    let agent = args.agent.clone().or_else(|| {
        std::env::var("MANTRA_UI_AGENT")
            .ok()
            .filter(|a| !a.trim().is_empty())
    });
    if let Some(agent) = agent {
        app.agent = Some(
            mantra_tui::agent::AgentConfig::parse(&agent)
                .map_err(|e| anyhow::anyhow!("--agent: {e}"))?,
        );
    }
    app.project = args.project.clone();
    app.mouse = !args.no_mouse;
    let mut measure = Measure {
        workload: paths.iter().map(|p| p.display().to_string()).collect(),
        ..Measure::default()
    };
    let outcome = match &args.headless {
        Some(size) => {
            let (w, h) = size
                .split_once('x')
                .and_then(|(w, h)| Some((w.parse::<u16>().ok()?, h.parse::<u16>().ok()?)))
                .context("--headless takes WxH")?;
            let mut terminal = Terminal::new(TestBackend::new(w, h))?;
            let outcome = run_loop(
                &mut terminal,
                &mut app,
                script,
                frames,
                args.panic_after,
                &mut measure,
                true,
            );
            if args.dump {
                for line in mantra_tui::screen_lines(terminal.backend().buffer()) {
                    println!("{line}");
                }
            }
            outcome
        }
        None => {
            if !io::stdout().is_terminal() {
                anyhow::bail!("stdout is not a terminal; use --headless WxH for an off-screen run");
            }
            let _guard = TerminalGuard::enter(app.mouse)?;
            let mut terminal = Terminal::new(CrosstermBackend::new(io::stdout()))?;
            run_loop(
                &mut terminal,
                &mut app,
                script,
                frames,
                args.panic_after,
                &mut measure,
                false,
            )
        }
    };
    if let Some(path) = &args.measure {
        let mut report = measure.summary();
        report["frames_detail"] = serde_json::to_value(&measure.frames)?;
        std::fs::write(path, serde_json::to_vec_pretty(&report)?)
            .with_context(|| format!("write {}", path.display()))?;
    }
    outcome
}

fn run_loop<B: Backend>(
    terminal: &mut Terminal<B>,
    app: &mut App,
    script: Vec<Action>,
    frames: Option<usize>,
    panic_after: Option<usize>,
    measure: &mut Measure,
    headless: bool,
) -> Result<()>
where
    B::Error: std::error::Error + Send + Sync + 'static,
{
    let mut script = script.into_iter();
    let mut drawn = 0usize;
    let mut previous: Option<ratatui::buffer::Buffer> = None;
    let size = terminal.size()?;
    measure.terminal_columns = size.width;
    measure.terminal_rows = size.height;
    app.handle(Action::Resize(size.width, size.height));
    let mut passes = 0usize;
    let mut mouse_captured = app.mouse;
    loop {
        if app.quit || frames.is_some_and(|n| drawn >= n) {
            break;
        }
        passes += 1;
        if panic_after.is_some_and(|n| passes > n) {
            panic!(
                "forced panic after {n} passes of the loop (--panic-after)",
                n = passes - 1
            );
        }
        let mut watch = Stopwatch::start();
        let action_name;
        if app.dirty {
            action_name = "draw".to_string();
        } else {
            let action = match script.next() {
                Some(action) => Some(action),
                None if headless => {
                    if frames.is_none() {
                        break;
                    }
                    // Off-screen with a frame budget, an idle tick is paced as the terminal
                    // loop's poll is, so a run over a live job tails it in real time.
                    std::thread::sleep(Duration::from_millis(50));
                    Some(Action::Tick)
                }
                None => {
                    if event::poll(Duration::from_millis(50))? {
                        mantra_tui::keys::action_for(event::read()?)
                    } else {
                        Some(Action::Tick)
                    }
                }
            };
            let Some(action) = action else { continue };
            action_name = format!("{action:?}");
            let was_tick = action == Action::Tick;
            // A command that reads or submits says so on a frame of its own before it runs.
            if !headless && app.announce(&action) {
                terminal.draw(|frame| app.render(frame))?;
            }
            app.handle(action);
            // Input that queued while this was handled is taken before the frame is drawn,
            // so a held key never waits behind frames nobody sees.
            if !headless {
                let mut drained = 0;
                while drained < 64 && !app.quit && event::poll(Duration::ZERO)? {
                    if let Some(next) = mantra_tui::keys::action_for(event::read()?) {
                        if app.announce(&next) {
                            terminal.draw(|frame| app.render(frame))?;
                        }
                        app.handle(next);
                    }
                    drained += 1;
                }
            }
            // `mouse on|off` takes effect at the terminal here.
            if !headless && app.mouse != mouse_captured {
                mouse_captured = app.mouse;
                let mut stdout = io::stdout();
                let _ = if mouse_captured {
                    execute!(stdout, EnableMouseCapture)
                } else {
                    execute!(stdout, DisableMouseCapture)
                };
            }
            // The diagnostic record's copy: the terminal's clipboard, where it accepts OSC 52.
            if let Some(text) = app.clipboard.take() {
                if !headless {
                    let mut stdout = io::stdout();
                    let _ = write!(stdout, "{}", mantra_tui::diagnostic::osc52(&text));
                    let _ = stdout.flush();
                }
            }
            if was_tick && !app.dirty {
                measure.idle();
                if headless {
                    drawn += 1;
                }
                continue;
            }
        }
        let handle = watch.lap();
        if !app.dirty {
            continue;
        }
        terminal.draw(|frame| app.render(frame))?;
        let draw = watch.lap();
        let changed = if headless {
            let current = terminal.current_buffer_mut().clone();
            let count = previous
                .as_ref()
                .map(|p| {
                    current
                        .content()
                        .iter()
                        .zip(p.content().iter())
                        .filter(|(a, b)| a != b)
                        .count()
                })
                .unwrap_or(current.content().len());
            previous = Some(current);
            Some(count)
        } else {
            None
        };
        measure.record(&action_name, handle, draw, changed);
        drawn += 1;
    }
    Ok(())
}
