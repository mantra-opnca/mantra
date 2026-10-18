//! The workspace state and what each action does to it. Rendering reads it; the terminal is
//! somewhere else, so the interaction tests drive this on a `TestBackend`.

use crate::action::Action;
use crate::command::{spec, Availability, Palette, COMMANDS};
use crate::layout;
use crate::open::{open_paths, Opened};
use crate::theme::{kind_of_status, StateKind, Theme};
use crate::views;
use mantra_api::data::EventRecord;
use mantra_api::jobs::{self, JobState};
use mantra_api::plot::diagnostics::{ResidualAxis, ResidualKind};
use mantra_api::plot::{self, PlotSpec, SeriesRole};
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
    /// Simulated observations by subject and replicate.
    Simulation,
    /// A residual against time or the prediction.
    Residuals,
    /// Eta shrinkage per random effect.
    Shrinkage,
}

impl MainView {
    pub fn word(self) -> &'static str {
        match self {
            MainView::Observations => "observations",
            MainView::Timeline => "timeline",
            MainView::FitTrace => "fit trace",
            MainView::Monitor => "monitor",
            MainView::Simulation => "simulation",
            MainView::Residuals => "residuals",
            MainView::Shrinkage => "shrinkage",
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
    /// The simulation replicate shown, or every replicate.
    pub replicate: Option<usize>,
    /// The residual drawn and what it is drawn against.
    pub residual: ResidualKind,
    pub residual_axis: ResidualAxis,
    /// `--jobs-root` and `--project`, for the `jobs` command.
    pub jobs_root: Option<PathBuf>,
    pub project: Option<PathBuf>,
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
            replicate: None,
            residual: ResidualKind::Cwres,
            residual_axis: ResidualAxis::Time,
            jobs_root: None,
            project: None,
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
        if let Some(report) = entry.simulation() {
            return plot::simulation::subjects(report);
        }
        if let Some(report) = entry.diagnostics() {
            return plot::diagnostics::subjects(report);
        }
        entry
            .fit()
            .and_then(|f| f.population_evaluation.as_ref())
            .map(|p| p.subjects.iter().map(|s| s.subject.clone()).collect())
            .unwrap_or_default()
    }

    /// The replicates a simulation report holds, in order.
    pub fn replicates(&self) -> Vec<usize> {
        let Some(report) = self.selected_entry().and_then(|e| e.simulation()) else {
            return Vec::new();
        };
        let mut out: Vec<usize> = Vec::new();
        for record in &report.records {
            if !out.contains(&record.replicate) {
                out.push(record.replicate);
            }
        }
        out.sort_unstable();
        out
    }

    /// Whether the strip under the plot is the report's own records rather than the events.
    pub fn strip_is_records(&self) -> bool {
        self.selected_entry().is_some_and(|e| {
            e.events().is_none() && (e.simulation().is_some() || e.diagnostics().is_some())
        })
    }

    /// The rows of the strip and the subject of each, for the cursor and Enter.
    fn strip_subjects(&self) -> Vec<String> {
        if self.strip_is_records() {
            views::records::rows(self)
                .2
                .into_iter()
                .map(|r| r.subject)
                .collect()
        } else {
            self.filtered_records()
                .iter()
                .map(|r| r.subject.0.clone())
                .collect()
        }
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

    /// The fit's subject predictions in the plot builders' form.
    fn subject_predictions(&self) -> Vec<plot::fit::SubjectPredictions> {
        let Some(population) = self
            .selected_entry()
            .and_then(|e| e.fit())
            .and_then(|f| f.population_evaluation.as_ref())
        else {
            return Vec::new();
        };
        population
            .subjects
            .iter()
            .map(|s| plot::fit::SubjectPredictions {
                subject: s.subject.clone(),
                points: s
                    .predictions
                    .iter()
                    .map(|p| plot::fit::PredictedPoint {
                        time: p.time,
                        prediction: p.prediction,
                        observation: p.observation,
                        record_state: p.record_state.clone(),
                        source_row: p.source_row,
                    })
                    .collect(),
            })
            .collect()
    }

    /// The plot the main panel shows now.
    pub fn plot_spec(&self) -> Option<PlotSpec> {
        let entry = self.selected_entry()?;
        match self.view {
            MainView::Observations => {
                let predictions = self.subject_predictions();
                let title = match entry.fit() {
                    Some(fit) => format!("Observations · {}", fit.objective_name()),
                    None => "Observations".to_string(),
                };
                let spec = match entry.events() {
                    Some(events) => {
                        let mut spec =
                            plot::timeline::observations_vs_time(events, self.subject.as_deref());
                        // The fit's individual prediction of the selected subject, drawn over
                        // the document's own observations.
                        let fitted = plot::fit::observations_with_predictions(
                            &title,
                            &predictions,
                            self.subject.as_deref(),
                        );
                        if let Some(predicted) = fitted
                            .series
                            .into_iter()
                            .find(|s| s.role == SeriesRole::Predicted)
                        {
                            spec.series.push(predicted);
                        }
                        for note in fitted.notes {
                            if note.contains("select a subject") {
                                spec.notes.push(note);
                            }
                        }
                        spec.title = title;
                        spec
                    }
                    None => {
                        if predictions.is_empty() {
                            return None;
                        }
                        plot::fit::observations_with_predictions(
                            &title,
                            &predictions,
                            self.subject.as_deref(),
                        )
                    }
                };
                Some(spec)
            }
            MainView::Timeline => Some(plot::timeline::event_timeline(
                entry.events()?,
                self.subject.as_deref(),
            )),
            MainView::FitTrace => {
                let fit = entry.fit()?;
                let iterations: Vec<plot::fit::TraceIteration> = fit
                    .iterations
                    .iter()
                    .map(|it| plot::fit::TraceIteration {
                        iteration: it.iteration,
                        objective: it.objective,
                        gradient_norm: it.gradient_norm,
                        rejection: it.rejection(),
                    })
                    .collect();
                Some(plot::fit::fit_trace(
                    &format!("Fit trace · {}", fit.objective_name()),
                    &iterations,
                ))
            }
            MainView::Monitor => entry
                .progress()
                .map(|p| views::monitor::trace_spec(&p.tail)),
            MainView::Simulation => Some(plot::simulation::simulated_observations(
                entry.simulation()?,
                self.subject.as_deref(),
                self.replicate,
            )),
            MainView::Residuals => Some(plot::diagnostics::residuals(
                entry.diagnostics()?,
                self.residual,
                self.residual_axis,
                self.subject.as_deref(),
            )),
            MainView::Shrinkage => Some(plot::diagnostics::eta_shrinkage(entry.diagnostics()?)),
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
        self.replicate = None;
        let entry = self.selected_entry();
        self.view = match entry {
            Some(Opened::Progress(_)) => MainView::Monitor,
            Some(Opened::FitOutput(_)) => MainView::FitTrace,
            Some(Opened::Simulation(_)) => MainView::Simulation,
            Some(Opened::Diagnostics(_)) => MainView::Residuals,
            Some(e) if e.events().is_none() && e.simulation().is_some() => MainView::Simulation,
            Some(e) if e.events().is_none() && e.diagnostics().is_some() => MainView::Residuals,
            _ => MainView::Observations,
        };
        self.dirty = true;
    }

    /// The selected job's state, where the selected artifact is a job.
    pub fn selected_job_state(&self) -> Option<JobState> {
        self.selected_entry()
            .and_then(|e| e.progress())
            .and_then(|p| p.job_state())
    }

    pub fn availability(&self, id: &str) -> Availability {
        let entry = self.selected_entry();
        let unavailable = |why: &str| Availability::Unavailable(why.to_string());
        match id {
            "subject" | "events" => match entry {
                Some(e)
                    if e.events().is_some()
                        || e.simulation().is_some()
                        || e.diagnostics().is_some()
                        || e.fit().is_some_and(|f| f.population_evaluation.is_some()) =>
                {
                    Availability::Available
                }
                Some(_) => unavailable("the selected artifact has no events"),
                None => unavailable("nothing is opened"),
            },
            "plot" | "log" => match entry {
                Some(e)
                    if e.events().is_some()
                        || e.fit().is_some()
                        || e.progress().is_some()
                        || e.simulation().is_some()
                        || e.diagnostics().is_some() =>
                {
                    Availability::Available
                }
                Some(_) => unavailable("the selected artifact has nothing to plot"),
                None => unavailable("nothing is opened"),
            },
            "replicate" => match entry {
                Some(e) if e.simulation().is_some() => Availability::Available,
                Some(_) => unavailable("the selected artifact is not a simulation report"),
                None => unavailable("nothing is opened"),
            },
            "residual" => match entry {
                Some(e) if e.diagnostics().is_some() => Availability::Available,
                Some(_) => unavailable("the selected artifact has no diagnostics"),
                None => unavailable("nothing is opened"),
            },
            "cancel" => match entry.and_then(|e| e.job()) {
                Some(_) => match self.selected_job_state() {
                    Some(JobState::Submitted | JobState::Running) => Availability::Available,
                    Some(JobState::Cancelling) => {
                        unavailable("a cancellation is already requested")
                    }
                    Some(state) => unavailable(&format!("the job is {}", state.word())),
                    None => unavailable("the job's state is not known"),
                },
                None => match entry {
                    Some(e) if e.progress().is_some() => {
                        unavailable("a progress file, not a job: nothing to cancel")
                    }
                    Some(_) => unavailable("the selected artifact is not a job"),
                    None => unavailable("nothing is opened"),
                },
            },
            "detach" => {
                if entry.is_some() {
                    Availability::Available
                } else {
                    unavailable("nothing is opened")
                }
            }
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
                    "" => match self.selected_entry() {
                        Some(e) if e.events().is_none() && e.simulation().is_some() => {
                            MainView::Simulation
                        }
                        Some(e) if e.events().is_none() && e.diagnostics().is_some() => {
                            MainView::Residuals
                        }
                        _ => MainView::Observations,
                    },
                    "observations" | "obs" => MainView::Observations,
                    "timeline" | "events" => MainView::Timeline,
                    "fit" | "trace" => MainView::FitTrace,
                    "monitor" => MainView::Monitor,
                    "simulation" | "sim" | "simulated" => MainView::Simulation,
                    "residuals" | "residual" | "res" => MainView::Residuals,
                    "shrinkage" | "eta" => MainView::Shrinkage,
                    other => {
                        return Err(format!(
                            "plot: `{other}` is not observations, timeline, fit, simulation, residuals or shrinkage"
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
                    MainView::Simulation if entry.and_then(|e| e.simulation()).is_none() => {
                        return Err(
                            "plot simulation: the selected artifact has no simulation report"
                                .into(),
                        )
                    }
                    MainView::Residuals | MainView::Shrinkage
                        if entry.and_then(|e| e.diagnostics()).is_none() =>
                    {
                        return Err(format!(
                            "plot {}: the selected artifact has no diagnostics",
                            view.word()
                        ))
                    }
                    MainView::Observations
                        if entry.is_some_and(|e| {
                            e.events().is_none()
                                && e.fit()
                                    .and_then(|f| f.population_evaluation.as_ref())
                                    .is_none()
                        }) =>
                    {
                        return Err(
                            "plot observations: the selected artifact has no observations".into(),
                        )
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
            "replicate" => {
                let replicates = self.replicates();
                if replicates.is_empty() {
                    return Err("replicate: the report holds no records".into());
                }
                let current = self
                    .replicate
                    .and_then(|k| replicates.iter().position(|&r| r == k));
                let chosen = match argument {
                    "" | "next" => Some(current.map(|i| (i + 1) % replicates.len()).unwrap_or(0)),
                    "prev" | "previous" => Some(
                        current
                            .map(|i| (i + replicates.len() - 1) % replicates.len())
                            .unwrap_or(replicates.len() - 1),
                    ),
                    "all" | "none" => None,
                    text => match text
                        .parse::<usize>()
                        .ok()
                        .and_then(|k| replicates.iter().position(|&r| r == k))
                    {
                        Some(i) => Some(i),
                        None => {
                            return Err(format!(
                                "replicate: `{text}` is not one of the {} replicates ({}..{})",
                                replicates.len(),
                                replicates[0],
                                replicates[replicates.len() - 1]
                            ))
                        }
                    },
                };
                self.replicate = chosen.map(|i| replicates[i]);
                self.events_cursor = 0;
                self.plot_cursor = 0;
                self.view = MainView::Simulation;
                Ok(match self.replicate {
                    Some(k) => format!("replicate {k}"),
                    None => "every replicate".into(),
                })
            }
            "residual" => {
                // Both words are read before either takes effect: a refused command changes
                // nothing.
                let mut words = argument.split_whitespace();
                let kind = match words.next() {
                    Some(kind) => Some(ResidualKind::parse(kind).ok_or_else(|| {
                        format!(
                            "residual: `{kind}` is not one of {}",
                            ResidualKind::ALL
                                .iter()
                                .map(|k| k.name())
                                .collect::<Vec<_>>()
                                .join(", ")
                        )
                    })?),
                    None => None,
                };
                let axis = match words.next() {
                    Some("time" | "t") => Some(ResidualAxis::Time),
                    Some("prediction" | "pred" | "p") => Some(ResidualAxis::Prediction),
                    Some(other) => {
                        return Err(format!("residual: `{other}` is not time or prediction"))
                    }
                    None => None,
                };
                if let Some(kind) = kind {
                    self.residual = kind;
                }
                if let Some(axis) = axis {
                    self.residual_axis = axis;
                }
                self.view = MainView::Residuals;
                self.plot_cursor = 0;
                Ok(format!(
                    "{} vs {}",
                    self.residual.name(),
                    match self.residual_axis {
                        ResidualAxis::Time => "time",
                        ResidualAxis::Prediction => "prediction",
                    }
                ))
            }
            "jobs" => {
                let explicit = if argument.is_empty() {
                    self.jobs_root.clone()
                } else {
                    Some(PathBuf::from(argument))
                };
                let root = jobs::jobs_root(
                    explicit.as_deref(),
                    self.project.as_deref(),
                    &jobs::root::process_env,
                )
                .path;
                if !root.is_dir() {
                    return Err(format!("jobs: {} does not exist yet", root.display()));
                }
                let before = self.opened.len();
                if self.paths.iter().any(|p| p == &root) {
                    return Err(format!("jobs: {} is already opened", root.display()));
                }
                self.opened.extend(open_paths(std::slice::from_ref(&root)));
                self.paths.push(root.clone());
                self.selected = before.min(self.opened.len().saturating_sub(1));
                self.after_selection();
                Ok(format!(
                    "jobs: {} ({} entries)",
                    root.display(),
                    self.opened.len() - before
                ))
            }
            "cancel" => {
                let Some(entry) = self.opened.get_mut(self.selected) else {
                    return Err("cancel: nothing is selected".into());
                };
                let Some(progress) = entry.progress_mut() else {
                    return Err("cancel: the selected artifact is not a job".into());
                };
                let Some((dir, _)) = &progress.job else {
                    return Err("cancel: a progress file, not a job".into());
                };
                let dir = dir.clone();
                jobs::request_cancel(&dir)
                    .map_err(|e| format!("cancel: {}: {e}", dir.display()))?;
                progress.reread_job();
                Ok(format!(
                    "cancel requested for {}; the supervisor ends the command",
                    dir.file_name()
                        .map(|n| n.to_string_lossy().into_owned())
                        .unwrap_or_default()
                ))
            }
            "detach" => {
                if self.opened.is_empty() {
                    return Err("detach: nothing is opened".into());
                }
                let entry = self.opened.remove(self.selected);
                let name = entry.name();
                let was_job = entry.job().is_some();
                // The path is dropped from the workspace too, so `refresh` does not bring it back;
                // a jobs root stays, since one entry of it was closed, not the root.
                let opened_as: Vec<PathBuf> = [
                    Some(entry.path().to_path_buf()),
                    entry.job().map(|(dir, _)| dir.to_path_buf()),
                ]
                .into_iter()
                .flatten()
                .collect();
                self.paths.retain(|p| !opened_as.contains(p));
                self.selected = self.selected.min(self.opened.len().saturating_sub(1));
                self.after_selection();
                Ok(if was_job {
                    format!("detached from {name}; the job keeps running")
                } else {
                    format!("closed {name}")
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
        let count = if self.strip_is_records() {
            views::records::rows(self).2.len()
        } else {
            self.filtered_records().len()
        };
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
            'c' => match self.run_command("cancel", "") {
                Ok(m) => self.set_status(m, StateKind::Warn),
                Err(m) => self.set_status(m, StateKind::Fail),
            },
            'd' => match self.run_command("detach", "") {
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
                // Select the row's subject, in the event table and the record strip alike.
                if let Some(id) = self.strip_subjects().get(self.events_cursor).cloned() {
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
            Action::Char('s') => match self.run_command("plot", "simulation") {
                Ok(m) => self.set_status(m, StateKind::Ok),
                Err(m) => self.set_status(m, StateKind::Fail),
            },
            Action::Char('e') => match self.run_command("plot", "residuals") {
                Ok(m) => self.set_status(m, StateKind::Ok),
                Err(m) => self.set_status(m, StateKind::Fail),
            },
            Action::Char('x') => {
                // The next residual kind.
                let index = ResidualKind::ALL
                    .iter()
                    .position(|k| *k == self.residual)
                    .unwrap_or(0);
                let next = ResidualKind::ALL[(index + 1) % ResidualKind::ALL.len()];
                match self.run_command("residual", next.name()) {
                    Ok(m) => self.set_status(m, StateKind::Ok),
                    Err(m) => self.set_status(m, StateKind::Fail),
                }
            }
            Action::Char('a') => {
                let axis = match self.residual_axis {
                    ResidualAxis::Time => "prediction",
                    ResidualAxis::Prediction => "time",
                };
                match self.run_command("residual", &format!("{} {axis}", self.residual.name())) {
                    Ok(m) => self.set_status(m, StateKind::Ok),
                    Err(m) => self.set_status(m, StateKind::Fail),
                }
            }
            Action::Char('N') => match self.run_command("replicate", "next") {
                Ok(m) => self.set_status(m, StateKind::Ok),
                Err(m) => self.set_status(m, StateKind::Fail),
            },
            Action::Char('P') => match self.run_command("replicate", "prev") {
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
        if self.strip_is_records() {
            views::records::render(frame, strip, self);
        } else {
            views::events::render(frame, strip, self);
        }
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
                (Focus::Plot, true) => {
                    "←→ cursor · o obs · t timeline · f fit · s sim · e residuals · x kind · l log"
                }
                (Focus::Plot, false) => {
                    "left/right cursor - o obs - t timeline - f fit - s sim - e residuals - x kind - l log"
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
            Line::from(
                "s / e / x / a    simulation / residuals / kind / axis         N / P replicate",
            ),
            Line::from(
                "c / d            cancel / detach the job      Esc          back to the palette",
            ),
            Line::from("q  Ctrl+C        quit; a running job is not touched"),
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
