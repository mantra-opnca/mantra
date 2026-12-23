//! Actions by focused panel.

use super::*;

impl App {
    pub fn handle(&mut self, action: Action) {
        // A tick redraws only when a feed moved; everything else is a change to show.
        if action == Action::Tick {
            self.tick();
            return;
        }
        self.dirty = true;
        if self.actions.len() == ACTIONS_CAPACITY {
            self.actions.pop_front();
            self.actions_dropped += 1;
        }
        self.actions.push_back(action.clone());
        if action == Action::Escape && self.agent_waiting.is_some() {
            if let Some(waiting) = self.agent_waiting.take() {
                let agent = waiting.agent.clone();
                waiting.abandon();
                self.set_status(
                    format!("stopped {agent}; nothing it would have said was read"),
                    StateKind::Warn,
                );
            }
            return;
        }
        if let Action::WaitAgent(limit) = action {
            self.wait_for_agent(limit.map(std::time::Duration::from_secs));
            return;
        }
        if matches!(
            action,
            Action::Click(..) | Action::WheelUp(..) | Action::WheelDown(..)
        ) {
            if self.mouse {
                self.handle_pointer(action);
            }
            return;
        }
        // A search takes the keys until it is closed; a key that leaves the panel closes it.
        if self.search.is_some() {
            if matches!(
                action,
                Action::Quit
                    | Action::Resize(..)
                    | Action::FocusNext
                    | Action::FocusPrev
                    | Action::FocusPalette
            ) {
                self.search = None;
            } else {
                self.handle_search(action);
                return;
            }
        }
        // `g` and `G` are the top and the end of whatever the keys scroll, as in a pager.
        let typing = self.focus == Focus::Palette && !self.help && self.report.is_none();
        let action = match action {
            Action::Char('g') if !typing => Action::Home,
            Action::Char('G') if !typing => Action::End,
            other => other,
        };
        if self.report.is_some() && !matches!(action, Action::Quit | Action::Resize(..)) {
            self.handle_report(action);
            return;
        }
        match action {
            Action::Tick | Action::WaitAgent(_) => unreachable!("handled above"),
            Action::Quit => {
                self.quit = true;
                return;
            }
            Action::Resize(w, h) => {
                self.size = (w, h);
                return;
            }
            Action::FocusPalette => {
                self.focus = Focus::Palette;
                self.palette_list = true;
                self.refresh_palette();
                return;
            }
            Action::FocusNext => {
                // In the palette, Tab fills the input with the highlighted command while
                // there is one to fill; with nothing typed, or the word complete, it moves on.
                if self.focus == Focus::Palette && !self.help && self.complete_open_path() {
                    return;
                }
                if self.focus == Focus::Palette && !self.help && self.palette.completable() {
                    if let Some(spec) = self.palette.complete() {
                        self.refresh_palette();
                        self.set_status(format!("{}: Enter runs it", spec.id), StateKind::Neutral);
                    }
                    return;
                }
                self.focus = self.focus.next();
                if self.focus == Focus::Palette {
                    self.refresh_palette();
                }
                return;
            }
            Action::FocusPrev => {
                self.focus = self.focus.prev();
                if self.focus == Focus::Palette {
                    self.refresh_palette();
                }
                return;
            }
            _ => {}
        }
        if self.help {
            let page = self.page() as u16;
            match action {
                Action::Escape | Action::Enter | Action::Char('?') | Action::Char('q') => {
                    self.help = false
                }
                Action::Char('/') => self.open_search(),
                Action::Up | Action::Char('k') => {
                    self.help_scroll = self.help_scroll.saturating_sub(1)
                }
                Action::Down | Action::Char('j') => {
                    self.help_scroll = self.help_scroll.saturating_add(1)
                }
                Action::PageUp => self.help_scroll = self.help_scroll.saturating_sub(page),
                Action::PageDown => self.help_scroll = self.help_scroll.saturating_add(page),
                Action::Home => self.help_scroll = 0,
                Action::End => self.help_scroll = u16::MAX,
                _ => {}
            }
            self.clamp_scroll();
            return;
        }
        match self.focus {
            Focus::Palette => self.handle_palette(action),
            Focus::Runs => self.handle_runs(action),
            Focus::Events => self.handle_events(action),
            Focus::Plot => self.handle_plot(action),
            Focus::Details => self.handle_details(action),
        }
        self.clamp_scroll();
    }

    /// Holds every scroll offset to what the last frame could show, so a key past the end
    /// accumulates nothing and the next key back moves at once.
    pub(crate) fn clamp_scroll(&mut self) {
        let max = &self.scroll_max;
        self.details_scroll = self.details_scroll.min(max.details.get());
        self.help_scroll = self.help_scroll.min(max.help.get());
        self.model_scroll.0 = self.model_scroll.0.min(max.page_rows.get());
        self.model_scroll.1 = self.model_scroll.1.min(max.page_columns.get());
        if let Some((_, _, scroll)) = &mut self.report {
            *scroll = (*scroll).min(max.report.get());
        }
    }

    /// Says `working: ...` on the status line where `action` is about to run a command that
    /// reads, binds, compares or submits: the loop draws that frame first, so a slow command
    /// never leaves the screen looking stuck. True when it said so.
    pub fn announce(&mut self, action: &Action) -> bool {
        const SLOW: &[&str] = &[
            "open",
            "refresh",
            "bind",
            "compare",
            "decide",
            "submit",
            "sync",
            "retrieve",
            "plotset",
            "export",
            "fit",
            "simulate",
            "diagnostics",
            "evaluate-population",
            "set",
            "unset",
            "project",
            "model",
            "jobs",
            "result",
        ];
        if self.help || self.report.is_some() {
            return false;
        }
        let what = match (self.focus, action) {
            (Focus::Palette, Action::Enter) => {
                let (word, _) = self.palette.parsed();
                if !SLOW.contains(&word.as_str()) {
                    return false;
                }
                self.palette.input.trim().to_string()
            }
            (Focus::Palette, _) => return false,
            (_, Action::Char('r')) => "refresh".to_string(),
            (_, Action::Char('C')) => "compare".to_string(),
            _ => return false,
        };
        self.set_status(
            format!("working: {what} {}", self.theme.glyph("…", "...")),
            StateKind::Running,
        );
        self.dirty = true;
        true
    }

    /// The diagnostic record's overlay: it scrolls, copies, toggles its full form and closes.
    pub(super) fn handle_report(&mut self, action: Action) {
        let page = self.page() as u16;
        let Some((text, full, scroll)) = &mut self.report else {
            return;
        };
        match action {
            Action::Up | Action::Char('k') => *scroll = scroll.saturating_sub(1),
            Action::Down | Action::Char('j') => *scroll = scroll.saturating_add(1),
            Action::PageUp => *scroll = scroll.saturating_sub(page),
            Action::PageDown => *scroll = scroll.saturating_add(page),
            Action::Home => *scroll = 0,
            Action::End => *scroll = u16::MAX,
            Action::Char('y') => {
                self.clipboard = Some(text.clone());
                self.set_status(
                    "the record was sent to the clipboard (OSC 52; a terminal that refuses it copies nothing: `report PATH` writes a file)",
                    StateKind::Neutral,
                );
            }
            Action::Char('f') => {
                let full = !*full;
                self.report = Some((crate::diagnostic::text(self, full), full, 0));
            }
            Action::Escape | Action::Enter | Action::Char('q') => self.report = None,
            _ => {}
        }
        self.clamp_scroll();
    }

    pub(super) fn shortcut(&mut self, c: char) -> bool {
        // Every key that is a command goes through the one dispatch, so its refusal reaches
        // the status line as the palette's would.
        let (id, argument): (&str, String) = match c {
            'q' => {
                self.quit = true;
                return true;
            }
            '?' => {
                self.help = true;
                self.help_scroll = 0;
                return true;
            }
            '/' => {
                self.open_search();
                return true;
            }
            '}' => ("panel", "next".into()),
            '{' => ("panel", "prev".into()),
            // The agent's key: the palette with `@` typed, the question to follow. With no
            // agent configured the palette's own refusal says how to start one.
            '@' => {
                self.focus = Focus::Palette;
                self.palette.set("@");
                self.refresh_palette();
                self.set_status(
                    match &self.agent {
                        Some(_) => "type the question for the agent; Enter asks it, and nothing it proposes runs until accepted",
                        None => "no agent is configured: start the workspace with --agent CMD (or MANTRA_UI_AGENT)",
                    }
                    .to_string(),
                    StateKind::Neutral,
                );
                return true;
            }
            ':' => {
                self.focus = Focus::Palette;
                self.palette_list = true;
                self.palette.clear();
                self.refresh_palette();
                return true;
            }
            'o' => ("plot", "observations".into()),
            't' => ("plot", "timeline".into()),
            'f' => ("plot", "fit".into()),
            's' => ("plot", "simulation".into()),
            'e' => ("plot", "residuals".into()),
            'v' => ("plot", "next".into()),
            'V' => ("plot", "prev".into()),
            'x' => {
                // The next residual kind.
                let index = ResidualKind::ALL
                    .iter()
                    .position(|k| *k == self.residual)
                    .unwrap_or(0);
                let next = ResidualKind::ALL[(index + 1) % ResidualKind::ALL.len()];
                ("residual", next.name().to_string())
            }
            'a' => {
                let axis = match self.residual_axis {
                    ResidualAxis::Time => "prediction",
                    ResidualAxis::Prediction => "time",
                };
                ("residual", format!("{} {axis}", self.residual.name()))
            }
            'E' => ("endpoint", "next".into()),
            'N' => ("replicate", "next".into()),
            'P' => ("replicate", "prev".into()),
            'n' => ("subject", "next".into()),
            'p' => ("subject", "prev".into()),
            'l' => ("log", String::new()),
            'r' => ("refresh", String::new()),
            'c' => ("cancel", String::new()),
            'd' => ("detach", String::new()),
            'm' => ("mark", String::new()),
            'M' => (
                "model",
                match self.view {
                    MainView::Model(ModelView::Listing) => "map".into(),
                    _ => "listing".into(),
                },
            ),
            'C' => ("compare", String::new()),
            'b' => ("compare", "next".into()),
            'B' => ("compare", "prev".into()),
            _ => return false,
        };
        self.dispatch(id, &argument, "key");
        true
    }

    pub(super) fn handle_runs(&mut self, action: Action) {
        match action {
            Action::Up => self.select_run(-1),
            Action::Down => self.select_run(1),
            Action::PageUp => self.select_run(-self.page()),
            Action::PageDown => self.select_run(self.page()),
            Action::Home => self.select_run(-(self.opened.len() as isize)),
            Action::End => self.select_run(self.opened.len() as isize),
            Action::Enter | Action::Right => self.focus = Focus::Details,
            Action::Escape => self.escape(),
            Action::Char('j') => self.select_run(1),
            Action::Char('k') => self.select_run(-1),
            Action::Char(c) => {
                self.shortcut(c);
            }
            _ => {}
        }
    }

    /// The sequence numbers of the selected feed's records, oldest first.
    pub(super) fn monitor_sequences(&self) -> Vec<u64> {
        self.selected_entry()
            .and_then(|e| e.progress())
            .map(|p| p.tail.iterations.iter().map(|e| e.sequence).collect())
            .unwrap_or_default()
    }

    /// Moves the monitor's record strip. Leaving the last record stops following the tail and
    /// holds the record reached, by its sequence number, so records that arrive do not move
    /// it; reaching the last record again follows.
    pub(super) fn monitor_move(&mut self, delta: isize) {
        let sequences = self.monitor_sequences();
        let Some(&last) = sequences.last() else {
            return;
        };
        let current = self
            .monitor_hold
            .and_then(|held| sequences.iter().position(|s| *s == held))
            .unwrap_or(sequences.len() - 1);
        let next = (current as isize)
            .saturating_add(delta)
            .clamp(0, sequences.len() as isize - 1) as usize;
        if next == sequences.len() - 1 {
            self.monitor_hold = None;
            self.set_status("following the tail", StateKind::Neutral);
        } else {
            if self.monitor_hold.is_none() {
                self.monitor_seen = last;
            }
            self.monitor_hold = Some(sequences[next]);
            self.set_status(
                format!(
                    "holding record {}; new records are counted, End follows the tail",
                    sequences[next]
                ),
                StateKind::Neutral,
            );
        }
    }

    /// How many records arrived since the strip stopped following.
    pub fn monitor_unseen(&self) -> usize {
        if self.monitor_hold.is_none() {
            return 0;
        }
        self.monitor_sequences()
            .iter()
            .filter(|s| **s > self.monitor_seen)
            .count()
    }

    pub(super) fn handle_events(&mut self, action: Action) {
        if matches!(
            self.view,
            MainView::Model(_) | MainView::Request | MainView::Agent | MainView::Result
        ) {
            self.handle_model(action);
            return;
        }
        if self.view == MainView::Monitor
            && self.selected_entry().and_then(|e| e.progress()).is_some()
        {
            match action {
                Action::Up | Action::Char('k') => self.monitor_move(-1),
                Action::Down | Action::Char('j') => self.monitor_move(1),
                Action::PageUp => self.monitor_move(-self.page()),
                Action::PageDown => self.monitor_move(self.page()),
                Action::Home => self.monitor_move(-(isize::MAX / 2)),
                Action::End => self.monitor_move(isize::MAX / 2),
                Action::Escape => self.escape(),
                Action::Char(c) => {
                    self.shortcut(c);
                }
                _ => {}
            }
            return;
        }
        match action {
            Action::Up => self.move_events(-1),
            Action::Down => self.move_events(1),
            Action::PageUp => self.move_events(-self.page()),
            Action::PageDown => self.move_events(self.page()),
            Action::Home => self.move_events(-(isize::MAX / 2)),
            Action::End => self.move_events(isize::MAX / 2),
            Action::Escape => self.escape(),
            Action::Enter => {
                // Select the row's subject, in the event table and the record strip alike.
                // A comparison's estimate or eigenvalue row names no subject: `subject ""`
                // would step to the next one.
                match self.strip_subjects().get(self.events_cursor).cloned() {
                    Some(id) if !id.is_empty() => {
                        self.dispatch("subject", &id, "key");
                    }
                    Some(_) => self.set_status(
                        "this row names no subject: nothing to select",
                        StateKind::Neutral,
                    ),
                    None => {}
                }
            }
            Action::Char('j') => self.move_events(1),
            Action::Char('k') => self.move_events(-1),
            Action::Char(c) => {
                self.shortcut(c);
            }
            _ => {}
        }
    }

    /// The model view scrolls as text: rows, and columns for a wide map.
    pub(super) fn handle_model(&mut self, action: Action) {
        let page = self.page() as u16;
        let (rows, columns) = &mut self.model_scroll;
        match action {
            Action::Up | Action::Char('k') => *rows = rows.saturating_sub(1),
            Action::Down | Action::Char('j') => *rows = rows.saturating_add(1),
            Action::PageUp => *rows = rows.saturating_sub(page),
            Action::PageDown => *rows = rows.saturating_add(page),
            Action::Left | Action::Char('h') => *columns = columns.saturating_sub(8),
            Action::Right => *columns = columns.saturating_add(8),
            Action::Home => self.model_scroll = (0, 0),
            Action::End => *rows = u16::MAX,
            Action::Escape => self.escape(),
            Action::Char(c) => {
                self.shortcut(c);
            }
            _ => {}
        }
    }

    pub(super) fn handle_plot(&mut self, action: Action) {
        if matches!(
            self.view,
            MainView::Model(_) | MainView::Request | MainView::Agent | MainView::Result
        ) {
            self.handle_model(action);
            return;
        }
        match action {
            Action::Left | Action::Char('[') | Action::Char('h') => self.move_cursor(-1),
            Action::Right | Action::Char(']') => self.move_cursor(1),
            Action::Home => self.move_cursor(-(isize::MAX / 2)),
            Action::End => self.move_cursor(isize::MAX / 2),
            Action::PageUp => self.move_cursor(-10),
            Action::PageDown => self.move_cursor(10),
            Action::Escape => self.escape(),
            // The time window: zoom about the cursor, pan by a quarter, reset.
            Action::Char('+') | Action::Char('=') => self.move_window(2.0, 0.0),
            Action::Char('-') => self.move_window(0.5, 0.0),
            Action::Char('<') | Action::Char(',') => self.move_window(1.0, -0.25),
            Action::Char('>') | Action::Char('.') => self.move_window(1.0, 0.25),
            Action::Char('0') => {
                self.dispatch("window", "all", "key");
            }
            Action::Char(c) => {
                self.shortcut(c);
            }
            _ => {}
        }
    }

    pub(super) fn handle_details(&mut self, action: Action) {
        match action {
            Action::Up | Action::Char('k') => {
                self.details_scroll = self.details_scroll.saturating_sub(1)
            }
            Action::Down | Action::Char('j') => {
                self.details_scroll = self.details_scroll.saturating_add(1)
            }
            Action::PageUp => {
                self.details_scroll = self.details_scroll.saturating_sub(self.page() as u16)
            }
            Action::PageDown => {
                self.details_scroll = self.details_scroll.saturating_add(self.page() as u16)
            }
            Action::Home => self.details_scroll = 0,
            Action::End => self.details_scroll = u16::MAX,
            Action::Escape => self.escape(),
            Action::Char(c) => {
                self.shortcut(c);
            }
            _ => {}
        }
    }
}
