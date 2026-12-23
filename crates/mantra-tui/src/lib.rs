//! `mantra ui` (issue #189): a keyboard-first terminal workspace over MANTRA's artifacts.
//!
//! A persistent command palette, a run list, an event table, portable plots, a details pane
//! and a live monitor, over one-off inputs (a run bundle, a model and events pair, a fit,
//! simulation or diagnostics output, a progress file, a job directory, a jobs root, a
//! project's `jobs/`). Stage 1 is the results explorer (plots over fit results, simulation
//! reports and diagnostics, a subject selection linked across the table, the plots and the
//! inspector); Stage 2 the monitor over detached jobs, with cancel and detach. Nothing here
//! changes a scientific artifact, and nothing here is a result: the workspace reads what the
//! CLI wrote and shows it with every record state and failure count it carries. `docs/tui.md`
//! records the design and `validation/tui/` the measurements.
//!
//! The crate is a library plus the `mantra-ui` binary, so the interaction tests drive [`App`]
//! on a `TestBackend` without a terminal.

pub mod action;
pub mod agent;
pub mod app;
pub mod check;
pub mod command;
pub mod diagnostic;
pub mod draft;
pub mod keys;
pub mod layout;
pub mod measure;
pub mod open;
pub mod request;
pub mod theme;
pub mod views;

pub use action::Action;
pub use app::{App, CompareView, ComparisonState, Focus, MainView};
pub use open::Opened;
pub use theme::Theme;

/// The rows of a rendered buffer as text: what a headless run dumps and the tests read.
pub fn screen_lines(buffer: &ratatui::buffer::Buffer) -> Vec<String> {
    let area = buffer.area;
    (0..area.height)
        .map(|y| {
            let mut line = String::new();
            let mut x = 0;
            while x < area.width {
                let cell = &buffer[(area.x + x, area.y + y)];
                line.push_str(cell.symbol());
                x += 1;
            }
            line.trim_end().to_string()
        })
        .collect()
}
