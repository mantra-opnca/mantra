//! The workspace state and what each action does to it. Rendering reads it; the terminal is
//! somewhere else, so the interaction tests drive this on a `TestBackend`.

use crate::action::Action;
use crate::command::{spec, Availability, Palette, COMMANDS};
use crate::layout;
use crate::open::{open_paths, Opened};
use crate::theme::{kind_of_status, StateKind, Theme};
use crate::views;
use mantra_api::data::EventRecord;
use mantra_api::plot::{self, Axis, Marker, PlotKind, PlotSpec, Point, Series, SeriesRole};
use ratatui::layout::{Constraint, Layout, Position, Rect};
use ratatui::style::Modifier;
use ratatui::text::{Line, Span};
use ratatui::widgets::{Block, Clear, Paragraph, Wrap};
use ratatui::Frame;
use std::collections::BTreeSet;
use std::path::PathBuf;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Focus {
    Palette,
    Runs,
    Plot,
    Events,
    Details,
}

impl Focus {
    const RING: [Focus; 5] = [
        Focus::Palette,
        Focus::Runs,
        Focus::Plot,
        Focus::Events,
        Focus::Details,
    ];

    fn next(self) -> Self {
        let i = Self::RING.iter().position(|f| *f == self).unwrap_or(0);
        Self::RING[(i + 1) % Self::RING.len()]
    }

    fn prev(self) -> Self {
        let i = Self::RING.iter().position(|f| *f == self).unwrap_or(0);
        Self::RING[(i + Self::RING.len() - 1) % Self::RING.len()]
    }

    /// The body column the panel is in, for the one-column layout.
    pub fn column(self) -> usize {
        match self {
            Focus::Palette | Focus::Runs => 0,
            Focus::Plot | Focus::Events => 1,
            Focus::Details => 2,
        }
    }

    pub fn word(self) -> &'static str {
        match self {
            Focus::Palette => "palette",
            Focus::Runs => "runs",
            Focus::Plot => "plot",
            Focus::Events => "events",
            Focus::Details => "details",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MainView {
    Observations,
    Timeline,
    FitTrace,
    Monitor,
}

impl MainView {
    pub fn word(self) -> &'static str {
        match self {
            MainView::Observations => "observations",
            MainView::Timeline => "timeline",
            MainView::FitTrace => "fit trace",
            MainView::Monitor => "monitor",
        }
    }
}

pub struct App {
    pub opened: Vec<Opened>,
    pub paths: Vec<PathBuf>,
    pub selected: usize,
    pub focus: Focus,
    pub palette: Palette,
    pub theme: Theme,
    pub view: MainView,
    pub subject: Option<String>,
    pub events_cursor: usize,
    pub plot_cursor: usize,
    pub log_y: bool,
    pub runs_filter: String,
    pub status: String,
    pub status_kind: StateKind,
    pub dirty: bool,
    pub quit: bool,
    pub help: bool,
    pub details_scroll: u16,
    pub size: (u16, u16),
    pub version: &'static str,
}

impl App {
    pub fn open(paths: Vec<PathBuf>, theme: Theme) -> Self {
        let opened = open_paths(&paths);
        let mut app = Self {
            opened,
            paths,
            selected: 0,
            focus: Focus::Palette,
            palette: Palette::new(),
            theme,
            view: MainView::Observations,
            subject: None,
            events_cursor: 0,
            plot_cursor: 0,
            log_y: false,
            runs_filter: String::new(),
            status: String::new(),
            status_kind: StateKind::Neutral,
            dirty: true,
            quit: false,
            help: false,
            details_scroll: 0,
            size: (0, 0),
            version: env!("CARGO_PKG_VERSION"),
        };
        app.after_selection();
        let total = app.opened.len();
        let invalid = app
            .opened
            .iter()
            .filter(|o| matches!(o, Opened::Invalid { .. }))
            .count();
        app.set_status(
            if total == 0 {
                "nothing opened".to_string()
            } else if invalid > 0 {
                format!("opened {total}, {invalid} could not be read")
            } else {
                format!("opened {total}")
            },
            if invalid > 0 {
                StateKind::Warn
            } else {
                StateKind::Ok
            },
        );
        app.refresh_palette();
        app
    }

    pub fn set_status(&mut self, text: impl Into<String>, kind: StateKind) {
        self.status = text.into();
        self.status_kind = kind;
        self.dirty = true;
    }

    pub fn selected_entry(&self) -> Option<&Opened> {
        self.opened.get(self.selected)
    }

    /// The run list after the filter, as indices into `opened`.
    pub fn visible_runs(&self) -> Vec<usize> {
        let filter = self.runs_filter.to_ascii_lowercase();
        self.opened
            .iter()
            .enumerate()
            .filter(|(_, entry)| {
                filter.is_empty()
                    || entry.name().to_ascii_lowercase().contains(&filter)
                    || entry.command().to_ascii_lowercase().contains(&filter)
                    || entry.status_word().contains(&filter)
            })
            .map(|(i, _)| i)
            .collect()
    }

    pub fn subjects(&self) -> Vec<String> {
        let Some(entry) = self.selected_entry() else {
            return Vec::new();
        };
        if let Some(events) = entry.events() {
            let mut seen = BTreeSet::new();
            let mut out = Vec::new();
            for record in &events.records {
                if seen.insert(record.subject.0.as_str()) {
                    out.push(record.subject.0.clone());
                }
            }
            return out;
        }
        entry
            .fit()
            .and_then(|f| f.population_evaluation.as_ref())
            .map(|p| p.subjects.iter().map(|s| s.subject.clone()).collect())
            .unwrap_or_default()
    }

    pub fn filtered_records(&self) -> Vec<&EventRecord> {
        let Some(events) = self.selected_entry().and_then(|e| e.events()) else {
            return Vec::new();
        };
        events
            .records
            .iter()
            .filter(|r| self.subject.as_ref().is_none_or(|s| &r.subject.0 == s))
            .collect()
    }

    /// The plot the main panel shows now.
    pub fn plot_spec(&self) -> Option<PlotSpec> {
        let entry = self.selected_entry()?;
        match self.view {
            MainView::Observations => {
                let mut spec = match entry.events() {
                    Some(events) => {
                        plot::timeline::observations_vs_time(events, self.subject.as_deref())
                    }
                    None => {
                        let population = entry.fit()?.population_evaluation.as_ref()?;
                        let mut spec = PlotSpec::new(
                            "Observations",
                            PlotKind::Scatter,
                            Axis::new("Time"),
                            Axis::new("Observation"),
                        );
                        let mut observed = Series {
                            name: "observed".into(),
                            role: SeriesRole::Observed,
                            marker: Marker::Point,
                            points: vec![],
                            labels: vec![],
                            uncertainty: None,
                        };
                        for s in population
                            .subjects
                            .iter()
                            .filter(|s| self.subject.as_ref().is_none_or(|id| &s.subject == id))
                        {
                            for p in &s.predictions {
                                if let Some(y) = p.observation {
                                    observed.points.push(Point { x: p.time, y });
                                    observed.labels.push(format!(
                                        "{} row {}",
                                        s.subject,
                                        p.source_row.unwrap_or(0)
                                    ));
                                }
                            }
                        }
                        spec.series.push(observed);
                        spec
                    }
                };
                if let Some(population) = entry.fit().and_then(|f| f.population_evaluation.as_ref())
                {
                    let mut predicted = Series {
                        name: "individual prediction".into(),
                        role: SeriesRole::Predicted,
                        marker: Marker::Line,
                        points: vec![],
                        labels: vec![],
                        uncertainty: None,
                    };
                    for s in population
                        .subjects
                        .iter()
                        .filter(|s| self.subject.as_ref().is_none_or(|id| &s.subject == id))
                    {
                        for p in &s.predictions {
                            predicted.points.push(Point {
                                x: p.time,
                                y: p.prediction,
                            });
                        }
                    }
                    if !predicted.points.is_empty() && self.subject.is_some() {
                        spec.series.push(predicted);
                    } else if !predicted.points.is_empty() {
                        spec.notes
                            .push("select a subject to draw its prediction".into());
                    }
                }
                if let Some(fit) = entry.fit() {
                    spec.provenance.model_semantic_hash = None;
                    spec.title = format!("Observations · {}", fit.objective_name());
                }
                Some(spec)
            }
            MainView::Timeline => Some(plot::timeline::event_timeline(
                entry.events()?,
                self.subject.as_deref(),
            )),
            MainView::FitTrace => {
                let fit = entry.fit()?;
                let mut spec = PlotSpec::new(
                    format!("Fit trace · {}", fit.objective_name()),
                    PlotKind::Line,
                    Axis::new("iteration"),
                    Axis::new("value"),
                );
                let mut objective = Series {
                    name: "objective".into(),
                    role: SeriesRole::Iteration,
                    marker: Marker::Line,
                    points: vec![],
                    labels: vec![],
                    uncertainty: None,
                };
                let mut gradient = Series {
                    name: "gradient norm".into(),
                    role: SeriesRole::Other,
                    marker: Marker::Line,
                    points: vec![],
                    labels: vec![],
                    uncertainty: None,
                };
                let mut rejected = Series {
                    name: "rejected step".into(),
                    role: SeriesRole::RejectedIteration,
                    marker: Marker::Point,
                    points: vec![],
                    labels: vec![],
                    uncertainty: None,
                };
                for it in &fit.iterations {
                    let x = it.iteration as f64;
                    objective.points.push(Point { x, y: it.objective });
                    objective.labels.push(format!("iteration {}", it.iteration));
                    gradient.points.push(Point {
                        x,
                        y: it.gradient_norm,
                    });
                    if it.rejected() {
                        rejected.points.push(Point { x, y: it.objective });
                        rejected.labels.push(it.rejection().unwrap_or_default());
                    }
                }
                for s in [objective, gradient, rejected] {
                    if !s.points.is_empty() {
                        spec.series.push(s);
                    }
                }
                Some(spec)
            }
            MainView::Monitor => entry
                .progress()
                .map(|p| views::monitor::trace_spec(&p.tail)),
        }
    }

    pub fn plot_cursor_for(&self, spec: &PlotSpec) -> Option<usize> {
        let count = views::plot::cursor_count(spec);
        (count > 0).then(|| self.plot_cursor.min(count - 1))
    }

    pub fn cursor_point(&self) -> Option<(String, f64, f64, Option<String>)> {
        let spec = self.plot_spec()?;
        let cursor = self.plot_cursor_for(&spec)?;
        views::plot::cursor_point(&spec, cursor)
    }

    fn after_selection(&mut self) {
        self.events_cursor = 0;
        self.plot_cursor = 0;
        self.details_scroll = 0;
        self.subject = None;
        let entry = self.selected_entry();
        self.view = match entry {
            Some(Opened::Progress(_)) => MainView::Monitor,
            Some(Opened::FitOutput(_)) => MainView::FitTrace,
            _ => MainView::Observations,
        };
        self.dirty = true;
    }

    pub fn availability(&self, id: &str) -> Availability {
        let entry = self.selected_entry();
        let unavailable = |why: &str| Availability::Unavailable(why.to_string());
        match id {
            "subject" | "events" => match entry {
                Some(e)
                    if e.events().is_some()
                        || e.fit().is_some_and(|f| f.population_evaluation.is_some()) =>
                {
                    Availability::Available
                }
                Some(_) => unavailable("the selected artifact has no events"),
                None => unavailable("nothing is opened"),
            },
            "plot" | "log" => match entry {
                Some(e) if e.events().is_some() || e.fit().is_some() || e.progress().is_some() => {
                    Availability::Available
                }
                Some(_) => unavailable("the selected artifact has nothing to plot"),
                None => unavailable("nothing is opened"),
            },
            "monitor" => match entry {
                Some(e) if e.progress().is_some() => Availability::Available,
                Some(_) => unavailable("the selected artifact is not a progress stream or a job"),
                None => unavailable("nothing is opened"),
            },
            "details" | "runs" | "refresh" | "search" => {
                if entry.is_some() {
                    Availability::Available
                } else {
                    unavailable("nothing is opened")
                }
            }
            _ => Availability::Available,
        }
    }

    pub fn refresh_palette(&mut self) {
        let availability = |id: &str| self.availability(id);
        // The palette borrows itself mutably while it asks; collect first.
        let table: Vec<(&'static str, Availability)> = COMMANDS
            .iter()
            .map(|c| (c.id, availability(c.id)))
            .collect();
        self.palette.refresh(&|id| {
            table
                .iter()
                .find(|(c, _)| *c == id)
                .map(|(_, a)| a.clone())
                .unwrap_or(Availability::Available)
        });
    }

    /// Runs a command by id with its argument; the result is the status line.
    pub fn run_command(&mut self, id: &str, argument: &str) -> Result<String, String> {
        if let Availability::Unavailable(reason) = self.availability(id) {
            return Err(format!("{id}: {reason}"));
        }
        match id {
            "quit" => {
                self.quit = true;
                Ok("bye".into())
            }
            "help" => {
                self.help = !self.help;
                Ok(if self.help {
                    "help shown; Esc closes it".into()
                } else {
                    "help closed".into()
                })
            }
            "open" => {
                if argument.is_empty() {
                    return Err("open: a path is needed".into());
                }
                let paths: Vec<PathBuf> = argument.split_whitespace().map(PathBuf::from).collect();
                let before = self.opened.len();
                self.opened.extend(open_paths(&paths));
                self.paths.extend(paths);
                self.selected = before.min(self.opened.len().saturating_sub(1));
                self.after_selection();
                Ok(format!("opened {} more", self.opened.len() - before))
            }
            "refresh" => {
                let selected = self.selected;
                self.opened = open_paths(&self.paths);
                self.selected = selected.min(self.opened.len().saturating_sub(1));
                self.after_selection();
                Ok(format!("re-read {} paths", self.paths.len()))
            }
            "runs" => {
                self.focus = Focus::Runs;
                Ok("runs".into())
            }
            "events" => {
                self.focus = Focus::Events;
                if self.view == MainView::Monitor {
                    self.view = MainView::Observations;
                }
                Ok("events".into())
            }
            "details" => {
                self.focus = Focus::Details;
                Ok("details".into())
            }
            "plot" => {
                let view = match argument {
                    "" | "observations" | "obs" => MainView::Observations,
                    "timeline" | "events" => MainView::Timeline,
                    "fit" | "trace" => MainView::FitTrace,
                    "monitor" => MainView::Monitor,
                    other => {
                        return Err(format!(
                            "plot: `{other}` is not observations, timeline or fit"
                        ))
                    }
                };
                let entry = self.selected_entry();
                match view {
                    MainView::Timeline if entry.and_then(|e| e.events()).is_none() => {
                        return Err("plot timeline: the selected artifact has no events".into())
                    }
                    MainView::FitTrace if entry.and_then(|e| e.fit()).is_none() => {
                        return Err("plot fit: the selected artifact has no fit".into())
                    }
                    MainView::Monitor if entry.and_then(|e| e.progress()).is_none() => {
                        return Err("monitor: the selected artifact has no progress stream".into())
                    }
                    _ => {}
                }
                self.view = view;
                self.focus = Focus::Plot;
                self.plot_cursor = 0;
                Ok(format!("plot: {}", view.word()))
            }
            "monitor" => {
                self.view = MainView::Monitor;
                self.focus = Focus::Plot;
                Ok("monitor".into())
            }
            "subject" => {
                let subjects = self.subjects();
                if subjects.is_empty() {
                    return Err("subject: none in the selected artifact".into());
                }
                let current = self
                    .subject
                    .as_ref()
                    .and_then(|s| subjects.iter().position(|x| x == s));
                let chosen = match argument {
                    "" | "next" => Some(current.map(|i| (i + 1) % subjects.len()).unwrap_or(0)),
                    "prev" | "previous" => Some(
                        current
                            .map(|i| (i + subjects.len() - 1) % subjects.len())
                            .unwrap_or(subjects.len() - 1),
                    ),
                    "all" | "none" => None,
                    id => match subjects.iter().position(|s| s == id) {
                        Some(i) => Some(i),
                        None => {
                            return Err(format!(
                                "subject: `{id}` is not one of the {} subjects",
                                subjects.len()
                            ))
                        }
                    },
                };
                self.subject = chosen.map(|i| subjects[i].clone());
                self.events_cursor = 0;
                self.plot_cursor = 0;
                if self.view == MainView::Monitor {
                    self.view = MainView::Observations;
                }
                Ok(match &self.subject {
                    Some(s) => format!("subject {s}"),
                    None => "all subjects".into(),
                })
            }
            "log" => {
                self.log_y = !self.log_y;
                Ok(if self.log_y {
                    "log y axis".into()
                } else {
                    "linear y axis".into()
                })
            }
            "search" => {
                self.runs_filter = argument.to_string();
                if let Some(&first) = self.visible_runs().first() {
                    if !self.visible_runs().contains(&self.selected) {
                        self.selected = first;
                        self.after_selection();
                    }
                }
                self.focus = Focus::Runs;
                Ok(format!("{} runs match", self.visible_runs().len()))
            }
            other => Err(format!("`{other}` is not a command; `help` lists them")),
        }
    }

    fn run_palette(&mut self) {
        let Some((id, argument)) = self.palette.resolve() else {
            return;
        };
        self.palette.remember();
        match self.run_command(&id, &argument) {
            Ok(message) => {
                self.set_status(message, StateKind::Ok);
                self.palette.clear();
            }
            Err(message) => self.set_status(message, StateKind::Fail),
        }
        self.refresh_palette();
    }

    fn select_run(&mut self, delta: isize) {
        let visible = self.visible_runs();
        if visible.is_empty() {
            return;
        }
        let position = visible
            .iter()
            .position(|&i| i == self.selected)
            .unwrap_or(0) as isize;
        let next = (position + delta).clamp(0, visible.len() as isize - 1) as usize;
        if visible[next] != self.selected {
            self.selected = visible[next];
            self.after_selection();
        }
    }

    fn move_events(&mut self, delta: isize) {
        let count = self.filtered_records().len();
        if count == 0 {
            return;
        }
        self.events_cursor =
            (self.events_cursor as isize + delta).clamp(0, count as isize - 1) as usize;
        self.dirty = true;
    }

    fn move_cursor(&mut self, delta: isize) {
        let count = self
            .plot_spec()
            .map(|s| views::plot::cursor_count(&s))
            .unwrap_or(0);
        if count == 0 {
            return;
        }
        self.plot_cursor =
            (self.plot_cursor as isize + delta).clamp(0, count as isize - 1) as usize;
        self.dirty = true;
    }

    fn page(&self) -> isize {
        (self.size.1 as isize / 3).max(5)
    }

    /// Reads the live feeds; true when something moved.
    pub fn tick(&mut self) -> bool {
        let mut changed = false;
        for entry in &mut self.opened {
            if let Some(progress) = entry.progress_mut() {
                changed |= progress.poll();
            }
        }
        if changed {
            self.dirty = true;
        }
        changed
    }

    pub fn handle(&mut self, action: Action) {
        // A tick redraws only when a feed moved; everything else is a change to show.
        if action == Action::Tick {
            self.tick();
            return;
        }
        self.dirty = true;
        match action {
            Action::Tick => unreachable!("handled above"),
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
                self.refresh_palette();
                return;
            }
            Action::FocusNext => {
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
            if matches!(
                action,
                Action::Escape | Action::Enter | Action::Char('?') | Action::Char('q')
            ) {
                self.help = false;
            }
            return;
        }
        match self.focus {
            Focus::Palette => self.handle_palette(action),
            Focus::Runs => self.handle_runs(action),
            Focus::Events => self.handle_events(action),
            Focus::Plot => self.handle_plot(action),
            Focus::Details => self.handle_details(action),
        }
    }

    fn handle_palette(&mut self, action: Action) {
        match action {
            Action::Char(c) => {
                self.palette.insert(c);
                self.refresh_palette();
            }
            Action::Paste(text) => {
                self.palette.paste(&text);
                self.refresh_palette();
            }
            Action::Backspace => {
                self.palette.backspace();
                self.refresh_palette();
            }
            Action::Delete => {
                self.palette.delete();
                self.refresh_palette();
            }
            Action::Left => self.palette.left(),
            Action::Right => self.palette.right(),
            Action::Home => self.palette.cursor = 0,
            Action::End => self.palette.cursor = self.palette.input.len(),
            Action::Up => self.palette.select_prev(),
            Action::Down => self.palette.select_next(),
            Action::Enter => self.run_palette(),
            Action::Escape => {
                if self.palette.input.is_empty() {
                    self.focus = Focus::Runs;
                } else {
                    self.palette.clear();
                    self.refresh_palette();
                }
            }
            _ => {}
        }
    }

    fn shortcut(&mut self, c: char) -> bool {
        match c {
            'q' => self.quit = true,
            '?' => self.help = true,
            '/' => {
                self.focus = Focus::Palette;
                self.palette.set("search ");
                self.refresh_palette();
            }
            ':' => {
                self.focus = Focus::Palette;
                self.palette.clear();
                self.refresh_palette();
            }
            'n' => {
                let _ = self
                    .run_command("subject", "next")
                    .map(|m| self.set_status(m, StateKind::Ok));
            }
            'p' => {
                let _ = self
                    .run_command("subject", "prev")
                    .map(|m| self.set_status(m, StateKind::Ok));
            }
            'l' => {
                let _ = self
                    .run_command("log", "")
                    .map(|m| self.set_status(m, StateKind::Ok));
            }
            'r' => match self.run_command("refresh", "") {
                Ok(m) => self.set_status(m, StateKind::Ok),
                Err(m) => self.set_status(m, StateKind::Fail),
            },
            _ => return false,
        }
        true
    }

    fn handle_runs(&mut self, action: Action) {
        match action {
            Action::Up => self.select_run(-1),
            Action::Down => self.select_run(1),
            Action::PageUp => self.select_run(-self.page()),
            Action::PageDown => self.select_run(self.page()),
            Action::Home => self.select_run(-(self.opened.len() as isize)),
            Action::End => self.select_run(self.opened.len() as isize),
            Action::Enter | Action::Right => self.focus = Focus::Details,
            Action::Escape => self.focus = Focus::Palette,
            Action::Char('j') => self.select_run(1),
            Action::Char('k') => self.select_run(-1),
            Action::Char(c) => {
                self.shortcut(c);
            }
            _ => {}
        }
    }

    fn handle_events(&mut self, action: Action) {
        match action {
            Action::Up => self.move_events(-1),
            Action::Down => self.move_events(1),
            Action::PageUp => self.move_events(-self.page()),
            Action::PageDown => self.move_events(self.page()),
            Action::Home => self.move_events(-(isize::MAX / 2)),
            Action::End => self.move_events(isize::MAX / 2),
            Action::Escape => self.focus = Focus::Palette,
            Action::Enter => {
                // Select the record's subject.
                if let Some(record) = self.filtered_records().get(self.events_cursor) {
                    let id = record.subject.0.clone();
                    let _ = self
                        .run_command("subject", &id)
                        .map(|m| self.set_status(m, StateKind::Ok));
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

    fn handle_plot(&mut self, action: Action) {
        match action {
            Action::Left | Action::Char('[') | Action::Char('h') => self.move_cursor(-1),
            Action::Right | Action::Char(']') => self.move_cursor(1),
            Action::Home => self.move_cursor(-(isize::MAX / 2)),
            Action::End => self.move_cursor(isize::MAX / 2),
            Action::PageUp => self.move_cursor(-10),
            Action::PageDown => self.move_cursor(10),
            Action::Escape => self.focus = Focus::Palette,
            Action::Char('t') => {
                let _ = self
                    .run_command("plot", "timeline")
                    .map(|m| self.set_status(m, StateKind::Ok));
            }
            Action::Char('o') => {
                let _ = self
                    .run_command("plot", "observations")
                    .map(|m| self.set_status(m, StateKind::Ok));
            }
            Action::Char('f') => match self.run_command("plot", "fit") {
                Ok(m) => self.set_status(m, StateKind::Ok),
                Err(m) => self.set_status(m, StateKind::Fail),
            },
            Action::Char(c) => {
                self.shortcut(c);
            }
            _ => {}
        }
    }

    fn handle_details(&mut self, action: Action) {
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
            Action::Escape => self.focus = Focus::Palette,
            Action::Char(c) => {
                self.shortcut(c);
            }
            _ => {}
        }
    }

    // ---- rendering ----

    pub fn render(&mut self, frame: &mut Frame) {
        let area = frame.area();
        self.size = (area.width, area.height);
        let suggestion_rows = if self.focus == Focus::Palette {
            self.palette.suggestions.len().min(6) as u16
        } else {
            0
        };
        let frame_layout = layout::frame(area, 1 + suggestion_rows);
        self.render_header(frame, frame_layout.header);
        self.render_palette(frame, frame_layout.palette, suggestion_rows);
        let body = layout::body(frame_layout.body, self.focus.column());
        if let Some(navigator) = body.navigator {
            views::runs::render(frame, navigator, self);
        }
        if let Some(main) = body.main {
            self.render_main(frame, main);
        }
        if let Some(inspector) = body.inspector {
            if self.view == MainView::Monitor
                && self.selected_entry().and_then(|e| e.progress()).is_some()
            {
                let block = views::panel(
                    "inspector",
                    self.selected_entry().map(|e| e.name()),
                    self.focus == Focus::Details,
                    &self.theme,
                );
                let paragraph = Paragraph::new(views::monitor::inspector_lines(self))
                    .block(block)
                    .wrap(Wrap { trim: false })
                    .scroll((self.details_scroll, 0));
                frame.render_widget(paragraph, inspector);
            } else {
                views::details::render(frame, inspector, self);
            }
        }
        self.render_footer(frame, frame_layout.footer);
        if self.help {
            self.render_help(frame, frame_layout.body);
        }
        self.dirty = false;
    }

    fn render_main(&self, frame: &mut Frame, area: Rect) {
        if self.view == MainView::Monitor {
            views::monitor::render(frame, area, self);
            return;
        }
        let (plot_area, strip) = layout::main_split(area);
        match self.plot_spec() {
            Some(spec) => views::plot::render(
                frame,
                plot_area,
                &spec,
                views::plot::PlotOptions {
                    log_y: self.log_y,
                    cursor: self.plot_cursor_for(&spec),
                    normalize_per_series: self.view == MainView::FitTrace,
                    focused: self.focus == Focus::Plot,
                },
                &self.theme,
            ),
            None => {
                let block = views::panel("plot", None, self.focus == Focus::Plot, &self.theme);
                let text = match self.selected_entry() {
                    Some(_) => "nothing to plot in the selected artifact",
                    None => "nothing opened",
                };
                frame.render_widget(
                    Paragraph::new(Span::styled(text, self.theme.dim())).block(block),
                    plot_area,
                );
            }
        }
        views::events::render(frame, strip, self);
    }

    fn render_header(&self, frame: &mut Frame, area: Rect) {
        let theme = &self.theme;
        let context = match self.selected_entry() {
            Some(entry) => format!(
                "{} {} {}",
                entry.name(),
                theme.glyph("·", "-"),
                self.view.word()
            ),
            None => "no artifact".to_string(),
        };
        let right = format!("v{} ", self.version);
        let left = vec![
            Span::styled(" mantra ui ", theme.accent()),
            Span::styled(format!("{} ", theme.glyph("│", "|")), theme.dim()),
            Span::raw(context),
        ];
        let left_width: usize = left.iter().map(|s| s.content.chars().count()).sum();
        let pad = (area.width as usize).saturating_sub(left_width + right.chars().count());
        let mut spans = left;
        spans.push(Span::raw(" ".repeat(pad)));
        spans.push(Span::styled(right, theme.dim()));
        frame.render_widget(Paragraph::new(Line::from(spans)), area);
    }

    fn render_palette(&self, frame: &mut Frame, area: Rect, suggestion_rows: u16) {
        let theme = &self.theme;
        let focused = self.focus == Focus::Palette;
        let block = Block::bordered().border_style(theme.border(focused));
        let inner = block.inner(area);
        frame.render_widget(block, area);
        if inner.height == 0 {
            return;
        }
        let [input_area, suggestions_area] =
            Layout::vertical([Constraint::Length(1), Constraint::Length(suggestion_rows)])
                .areas(inner);
        let mut spans = vec![
            Span::styled("> ", theme.accent()),
            Span::raw(self.palette.input.clone()),
        ];
        if !focused {
            let hint = match (self.focus, theme.glyphs) {
                (Focus::Runs, true) => {
                    "↑↓ select · Enter details · / search · n/p subject · q quit"
                }
                (Focus::Runs, false) => {
                    "up/down select - Enter details - / search - n/p subject - q quit"
                }
                (Focus::Events, true) => "↑↓ records · Enter select subject · n/p subject",
                (Focus::Events, false) => "up/down records - Enter select subject - n/p subject",
                (Focus::Plot, true) => "←→ cursor · o observations · t timeline · f fit · l log",
                (Focus::Plot, false) => {
                    "left/right cursor - o observations - t timeline - f fit - l log"
                }
                (Focus::Details, true) => "↑↓ scroll",
                (Focus::Details, false) => "up/down scroll",
                (Focus::Palette, _) => "",
            };
            let used: usize = 2 + self.palette.input.chars().count();
            let pad = (input_area.width as usize).saturating_sub(used + hint.chars().count() + 1);
            spans.push(Span::raw(" ".repeat(pad)));
            spans.push(Span::styled(hint, theme.dim()));
        }
        frame.render_widget(Paragraph::new(Line::from(spans)), input_area);
        if focused {
            let cursor_x =
                input_area.x + 2 + self.palette.input[..self.palette.cursor].chars().count() as u16;
            frame.set_cursor_position(Position::new(
                cursor_x.min(input_area.right().saturating_sub(1)),
                input_area.y,
            ));
            let lines: Vec<Line> = self
                .palette
                .suggestions
                .iter()
                .take(suggestion_rows as usize)
                .enumerate()
                .map(|(i, s)| {
                    let selected = i == self.palette.selected;
                    let marker = if selected {
                        theme.glyph("▸", ">")
                    } else {
                        " "
                    };
                    let mut spans = vec![
                        Span::styled(format!("{marker} {:<2}", i + 1), theme.dim()),
                        Span::styled(
                            format!("{:<10}", s.spec.id),
                            if selected {
                                theme.accent().add_modifier(Modifier::REVERSED)
                            } else {
                                theme.accent()
                            },
                        ),
                        Span::raw(" "),
                    ];
                    match &s.availability {
                        Availability::Available => {
                            let mut text = s.spec.description.to_string();
                            if let Some(argument) = s.spec.argument {
                                text = format!("{text} ({argument})");
                            }
                            spans.push(Span::raw(views::clip(
                                &text,
                                (input_area.width as usize).saturating_sub(16),
                            )));
                        }
                        Availability::Unavailable(reason) => {
                            spans.push(Span::styled(format!("unavailable: {reason}"), theme.dim()));
                        }
                    }
                    Line::from(spans)
                })
                .collect();
            frame.render_widget(Paragraph::new(lines), suggestions_area);
        }
    }

    fn render_footer(&self, frame: &mut Frame, area: Rect) {
        let theme = &self.theme;
        let keys = if theme.glyphs {
            "q quit │ ? help │ Ctrl+P palette │ Tab panel │ ↑↓ navigate │ Enter select"
        } else {
            "q quit | ? help | Ctrl+P palette | Tab panel | up/down navigate | Enter select"
        };
        let status = if self.status.is_empty() {
            String::new()
        } else {
            format!("{} ", self.status)
        };
        let status_span = Span::styled(status.clone(), theme.state(self.status_kind));
        let pad =
            (area.width as usize).saturating_sub(keys.chars().count() + status.chars().count() + 2);
        let line = Line::from(vec![
            Span::styled(format!(" {keys}"), theme.dim()),
            Span::raw(" ".repeat(pad)),
            status_span,
        ]);
        frame.render_widget(Paragraph::new(line), area);
    }

    fn render_help(&self, frame: &mut Frame, area: Rect) {
        let theme = &self.theme;
        let width = area.width.min(72);
        let height = area.height.min(24);
        let popup = Rect::new(
            area.x + (area.width - width) / 2,
            area.y + (area.height - height) / 2,
            width,
            height,
        );
        frame.render_widget(Clear, popup);
        let mut lines = vec![
            Line::from(Span::styled("Keys", theme.accent())),
            Line::from("Tab / Shift+Tab  next / previous panel        Ctrl+P or :  the palette"),
            Line::from("↑ ↓ j k          move                          Enter        select"),
            Line::from("← → [ ]          plot cursor                   l            log y axis"),
            Line::from("n / p            next / previous subject       /            search runs"),
            Line::from("o / t / f        observations / timeline / fit r            refresh"),
            Line::from("Esc              back to the palette           q  Ctrl+C    quit"),
            Line::from(""),
            Line::from(Span::styled("Commands", theme.accent())),
        ];
        for command in COMMANDS {
            let argument = command
                .argument
                .map(|a| format!(" {a}"))
                .unwrap_or_default();
            lines.push(Line::from(vec![
                Span::styled(format!("{:<10}", command.id), theme.accent()),
                Span::raw(format!("{argument:<28} {}", command.description)),
            ]));
        }
        let block = Block::bordered()
            .title(" help (Esc closes) ")
            .border_style(theme.accent());
        frame.render_widget(
            Paragraph::new(lines)
                .block(block)
                .wrap(Wrap { trim: false }),
            popup,
        );
    }
}

impl Default for App {
    fn default() -> Self {
        Self::open(Vec::new(), Theme::plain())
    }
}

pub fn status_kind_of(word: &str) -> StateKind {
    kind_of_status(word)
}

pub fn command_spec(id: &str) -> Option<&'static crate::command::CommandSpec> {
    spec(id)
}
