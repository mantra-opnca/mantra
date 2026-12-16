//! The workspace state and what each action does to it. Rendering reads it; the terminal is
//! somewhere else, so the interaction tests drive this on a `TestBackend`.

use crate::action::Action;
use crate::command::{spec, Availability, Palette, COMMANDS};
use crate::draft::Draft;
use crate::layout;
use crate::open::{open_paths, Opened};
use crate::theme::{kind_of_status, StateKind, Theme};
use crate::views::{self, clip};
use mantra_api::data::EventRecord;
use mantra_api::jobs::{self, JobState};
use mantra_api::plot::diagnostics::{ResidualAxis, ResidualKind};
use mantra_api::plot::v1alpha1::{AxisScale, PlotSpec};
use mantra_api::plot::{self, Figure};
use mantra_api::project::comparison::{CandidateResult, Comparison};
use mantra_api::project::decision::{DecisionInput, Outcome};
use mantra_api::project::{
    self as project, Agent, FigureManifest, Recorder, RefKind, RefTarget, Store,
};
use ratatui::layout::{Constraint, Layout, Position, Rect};
use ratatui::style::Modifier;
use ratatui::text::{Line, Span};
use ratatui::widgets::{Block, Clear, Paragraph, Wrap};
use ratatui::Frame;
use std::collections::{BTreeSet, HashMap, VecDeque};
use std::path::{Path, PathBuf};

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
    /// The comparison workspace (issue #290) over the marked project runs.
    Compare(CompareView),
    /// A project figure (issue #87): its recorded specification, or a plotset's figures in turn.
    Figure,
    /// The selected artifact's model package as text (issues #189, #223).
    Model(ModelView),
    /// The analysis request being prepared, as the CLI's dry run resolves it (issue #189).
    Request,
    /// The agent's answer under review (issue #189, Stage 6).
    Agent,
}

/// The pages of the model view.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ModelView {
    /// `mantra model show`'s listing.
    Listing,
    /// The N2 map of the compiled plan with its relation ledger.
    Map,
    /// The draft's edits: each operation, the diff against the saved file, whether it compiles.
    Draft,
    /// What a `mantra model` leaf that edits nothing printed (`kinds`, `templates`, `check`).
    Output,
}

/// The three views of a comparison: the estimates side by side as relative differences with
/// their declared intervals, the metric spectra with the null cutoff, and every subject's
/// difference of objective term.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CompareView {
    Estimates,
    Spectrum,
    Subjects,
}

impl MainView {
    /// The order `v` (`plot next`) cycles the views in; the unavailable ones are skipped.
    pub const RING: [MainView; 13] = [
        MainView::Observations,
        MainView::Timeline,
        MainView::FitTrace,
        MainView::Simulation,
        MainView::Residuals,
        MainView::Shrinkage,
        MainView::Monitor,
        MainView::Compare(CompareView::Estimates),
        MainView::Compare(CompareView::Spectrum),
        MainView::Compare(CompareView::Subjects),
        MainView::Figure,
        MainView::Model(ModelView::Listing),
        MainView::Model(ModelView::Map),
    ];

    pub fn word(self) -> &'static str {
        match self {
            MainView::Observations => "observations",
            MainView::Timeline => "timeline",
            MainView::FitTrace => "fit trace",
            MainView::Monitor => "monitor",
            MainView::Simulation => "simulation",
            MainView::Residuals => "residuals",
            MainView::Shrinkage => "shrinkage",
            MainView::Compare(CompareView::Estimates) => "compare: estimates",
            MainView::Compare(CompareView::Spectrum) => "compare: spectrum",
            MainView::Compare(CompareView::Subjects) => "compare: subjects",
            MainView::Figure => "figure",
            MainView::Model(ModelView::Listing) => "model",
            MainView::Model(ModelView::Map) => "model map",
            MainView::Model(ModelView::Draft) => "model draft",
            MainView::Model(ModelView::Output) => "model output",
            MainView::Request => "request",
            MainView::Agent => "agent",
        }
    }
}

/// The project figures the main panel steps through (issue #87): a plotset's plots in its order,
/// each with its current figure where it has been rendered, or one figure opened by id.
#[derive(Debug, Clone)]
pub struct FigureState {
    pub project: PathBuf,
    /// The plotset's name, where one was opened.
    pub plotset: Option<String>,
    /// (the plot's name or the figure's short id, its current figure's id).
    pub entries: Vec<(String, Option<String>)>,
    pub index: usize,
    /// The shown figure's recorded specification and manifest.
    pub figure: Option<(Figure, FigureManifest)>,
}

/// The frontend a plotset rendering runs its checks and builders under: their reports go to files,
/// so stdout is dropped, and their warnings are kept for the status line.
struct Quiet {
    warnings: std::cell::RefCell<Vec<String>>,
}

impl mantra_cli::Frontend for Quiet {
    fn stdout(&self, _: &str) {}
    fn warning(&self, message: &str) {
        self.warnings.borrow_mut().push(message.to_string());
    }
    fn environment(&self) -> mantra_api::bundle::BundleEnvironment {
        mantra_api::bundle::BundleEnvironment::capture(vec!["mantra-ui".into()])
    }
}

/// The comparison shown: the record as `mantra_project::compare` built it (recorded or not),
/// the project it was built over, and which compared candidate is B.
#[derive(Debug, Clone)]
pub struct ComparisonState {
    pub project: PathBuf,
    pub comparison: Comparison,
    /// Index into `comparison.results`: 0 is the reference, so B is at least 1.
    pub candidate: usize,
    /// The comparison id once `compare save` recorded it.
    pub recorded: Option<String>,
    /// The last decision `decide` recorded over it.
    pub decided: Option<String>,
    /// That decision's outcome in words and its rationale, as the inspector shows them.
    pub decided_detail: Option<(String, String)>,
    /// The marks it was built from: `compare` returns to it for as long as they stand.
    pub built_from: Vec<(PathBuf, String)>,
    /// The run, view and panel the comparison was started from: `compare clear` goes back.
    pub origin: (usize, MainView, Focus),
    /// The comparison view and cursors `compare open` left, for the way back.
    pub left_at: Option<(CompareView, usize, usize)>,
}

impl ComparisonState {
    /// The compared candidate the table and the inspector show, where one was compared.
    pub fn candidate_result(&self) -> Option<&CandidateResult> {
        self.comparison.results.get(self.candidate.max(1))
    }

    /// How many candidates were compared (the results without the reference).
    pub fn compared_candidates(&self) -> usize {
        self.comparison.results.len().saturating_sub(1)
    }

    /// The mark of an attempt in this comparison: `A` for the reference, then `B`, `C`, ...
    /// in the order the candidates were named, every standing counted.
    pub fn letter_of(&self, attempt_id: &str) -> Option<char> {
        plot::project_comparison::letter_of(&self.comparison, attempt_id)
    }

    /// The attempt marked with `letter`, where one is.
    pub fn attempt_of(&self, letter: char) -> Option<&str> {
        let position = (letter.to_ascii_uppercase() as u32).checked_sub('A' as u32)? as usize;
        self.comparison
            .candidates
            .get(position)
            .map(|c| c.attempt_id.as_str())
    }

    /// The pair every comparison view is about, in the words every panel uses.
    pub fn pair(&self) -> String {
        match self.candidate_result() {
            Some(candidate) => format!(
                "A reference {} vs {} candidate {} ({} of {})",
                self.comparison.reference,
                self.candidate_letter(),
                candidate.attempt_id,
                self.candidate.max(1),
                self.compared_candidates()
            ),
            None => format!(
                "A reference {}, no compared candidate",
                self.comparison.reference
            ),
        }
    }

    /// What an attempt is to this comparison, and how to bring it into the pair.
    pub fn role_of(&self, attempt_id: &str) -> String {
        let Some(letter) = self.letter_of(attempt_id) else {
            return "not in this comparison (m marks it, then C compares again)".into();
        };
        if attempt_id == self.comparison.reference {
            return "A, the reference".into();
        }
        if self
            .candidate_result()
            .is_some_and(|c| c.attempt_id == attempt_id)
        {
            return format!("{letter}, the candidate shown");
        }
        let standing = self
            .comparison
            .candidates
            .iter()
            .find(|c| c.attempt_id == attempt_id)
            .map(|c| &c.standing);
        match standing {
            Some(
                project::comparison::Standing::Failed { reason }
                | project::comparison::Standing::Indeterminate { reason },
            ) => format!(
                "{letter}, {}: {reason}",
                standing.map(|s| s.word()).unwrap_or_default()
            ),
            _ => format!("{letter}, a compared candidate (`compare show {letter}` shows it)"),
        }
    }

    /// The letter of the candidate shown (`B` where none was compared).
    pub fn candidate_letter(&self) -> char {
        self.candidate_result()
            .and_then(|c| self.letter_of(&c.attempt_id))
            .unwrap_or('B')
    }
}

/// One command the workspace ran, with where it came from and how it ended: what the status
/// line said, kept so a confusing sequence can be reported and replayed (`report`).
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize)]
pub struct JournalEntry {
    /// `palette` (typed) or `key` (a shortcut or a contextual action).
    pub source: &'static str,
    pub command: String,
    pub argument: String,
    pub ok: bool,
    pub message: String,
}

/// How many commands the journal keeps.
pub const JOURNAL_CAPACITY: usize = 200;

/// How many actions are kept for a replay script.
pub const ACTIONS_CAPACITY: usize = 2_000;

/// What the views show of the selected artifact, by identity: read before a selection or a
/// re-read, and put back after it where it still exists.
#[derive(Debug, Clone)]
struct Kept {
    subject: Option<String>,
    replicate: Option<usize>,
    window: Option<(f64, f64)>,
    view: MainView,
    /// The strip's row: its subject and source row.
    record: Option<(String, u64)>,
}

/// A status with what fell back appended, each with its reason.
/// A session id: sixteen hex digits from the process's random hasher keys and the clock, so it
/// differs between runs and says nothing about the user or the machine.
fn session_id() -> String {
    use std::hash::{BuildHasher, Hasher};
    let mut hasher = std::collections::hash_map::RandomState::new().build_hasher();
    let now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or_default();
    hasher.write_u128(now);
    format!("{:016x}", hasher.finish())
}

fn with_notes(status: String, notes: &[String]) -> String {
    if notes.is_empty() {
        status
    } else {
        format!("{status}; {}", notes.join("; "))
    }
}

/// A file as it was when an artifact was read from it: enough to tell cheaply that it may
/// have changed, and its content's hash to tell whether it did.
#[derive(Debug, Clone, PartialEq, Eq)]
struct Stamp {
    len: u64,
    modified: Option<std::time::SystemTime>,
    hash: u64,
}

impl Stamp {
    fn of(path: &std::path::Path) -> Option<Self> {
        let bytes = std::fs::read(path).ok()?;
        let metadata = std::fs::metadata(path).ok()?;
        Some(Self {
            len: metadata.len(),
            modified: metadata.modified().ok(),
            hash: Self::hash(&bytes),
        })
    }

    fn hash(bytes: &[u8]) -> u64 {
        use std::hash::{Hash, Hasher};
        let mut hasher = std::collections::hash_map::DefaultHasher::new();
        bytes.hash(&mut hasher);
        hasher.finish()
    }
}

/// How many ticks pass between two looks at the opened files (a tick is 50 ms).
pub const DISK_CHECK_TICKS: u32 = 40;

/// How many suggestions the palette drops below its input; the digit keys pick among these.
pub const SUGGESTION_ROWS: usize = 6;

pub struct App {
    pub opened: Vec<Opened>,
    pub paths: Vec<PathBuf>,
    pub selected: usize,
    pub focus: Focus,
    pub palette: Palette,
    /// The command list was asked for (Ctrl+P, `:`, Enter or an arrow on an empty palette);
    /// otherwise it drops below the input only once something is typed, so the result of a
    /// command is never drawn under a stale list.
    pub palette_list: bool,
    pub theme: Theme,
    pub view: MainView,
    pub subject: Option<String>,
    /// The endpoint the workspace follows by its declared id, or every endpoint (issue #423).
    pub endpoint: Option<String>,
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
    /// Where the observations view takes its prediction curves from (`curves`, issue #327): the
    /// predictions at the records, or the run's output traces.
    pub trace_curves: bool,
    /// Display labels on (`labels`): ids shown as their symbols on plots and tables.
    pub labels: bool,
    /// The time window the plots show, where their x axis is time; `None` is the whole range.
    pub x_window: Option<(f64, f64)>,
    pub runs_filter: String,
    /// The project runs marked for a comparison, as (project, attempt id), the reference first.
    pub marks: Vec<(PathBuf, String)>,
    pub comparison: Option<ComparisonState>,
    /// The project figures shown (issue #87).
    pub figures: Option<FigureState>,
    /// A recorder to stamp records with instead of the clock and the user: for the tests, so a
    /// record the workspace writes is byte for byte the one the CLI writes.
    pub fixed_recorder: Option<Recorder>,
    /// Every action handled but the ticks, newest last, bounded (`ACTIONS_CAPACITY`); with
    /// how many were dropped from the front. `report --full` writes them as a script.
    pub actions: VecDeque<Action>,
    pub actions_dropped: usize,
    /// The diagnostic record shown over the workspace (`report`): its text, whether it is the
    /// full form, and the overlay's scroll.
    pub report: Option<(String, bool, u16)>,
    /// Text the terminal loop is to put on the clipboard (OSC 52), then forget.
    pub clipboard: Option<String>,
    /// Every command run, newest last, bounded (`JOURNAL_CAPACITY`).
    pub journal: VecDeque<JournalEntry>,
    /// The progress record the monitor's strip holds while the user reads above the tail, by
    /// its sequence number; `None` follows the tail.
    pub monitor_hold: Option<u64>,
    /// The last sequence number that was there when the strip stopped following.
    pub monitor_seen: u64,
    /// The configured agent (`--agent`, `MANTRA_UI_AGENT`); none by default (issue #189, Stage 6).
    pub agent: Option<crate::agent::AgentConfig>,
    /// The agent being asked, and its last answer under review.
    pub agent_waiting: Option<crate::agent::Waiting>,
    pub exchange: Option<crate::agent::Exchange>,
    /// The session's earlier exchanges, oldest first: a request carries the latest of them
    /// (issue #335).
    pub agent_history: Vec<crate::agent::Exchange>,
    /// The session's id, the same for every question of one run; it carries nothing about the
    /// user or the machine.
    pub session_id: String,
    /// The analysis request being prepared (`fit`, `set`, `submit`).
    pub request: Option<crate::request::Request>,
    /// The `mantra` executable a submission runs and its job's supervisor is: `MANTRA_CLI`,
    /// the one beside this executable, or `PATH`; why none was found otherwise.
    pub mantra: Result<PathBuf, String>,
    /// The revision drafts (`model revise`), by project and revision, to their draft's key.
    pub revision_drafts: HashMap<(PathBuf, String), PathBuf>,
    /// The last revision `model commit` recorded: its project, id and the view of the run it
    /// was revised from, for `fit revision`.
    pub committed: Option<(PathBuf, String, String)>,
    /// The models being edited, by the file each is saved to.
    pub drafts: HashMap<PathBuf, Draft>,
    /// The model view's scroll, rows then columns.
    pub model_scroll: (u16, u16),
    /// What the last `mantra model` leaf that edits nothing printed.
    pub model_output: String,
    /// Every watched file as it was read, and the ones found changed since.
    stamps: HashMap<PathBuf, Stamp>,
    pub changed_on_disk: std::collections::BTreeSet<PathBuf>,
    disk_ticks: u32,
    /// Whether the command running now had to fall back on something it could not keep.
    fell_back: bool,
    pub status: String,
    pub status_kind: StateKind,
    pub dirty: bool,
    pub quit: bool,
    pub help: bool,
    pub help_scroll: u16,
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
            palette_list: false,
            theme,
            view: MainView::Observations,
            subject: None,
            endpoint: None,
            replicate: None,
            residual: ResidualKind::Cwres,
            residual_axis: ResidualAxis::Time,
            jobs_root: None,
            project: None,
            events_cursor: 0,
            plot_cursor: 0,
            log_y: false,
            trace_curves: false,
            labels: false,
            x_window: None,
            runs_filter: String::new(),
            marks: Vec::new(),
            comparison: None,
            figures: None,
            fixed_recorder: None,
            actions: VecDeque::new(),
            actions_dropped: 0,
            report: None,
            clipboard: None,
            journal: VecDeque::new(),
            monitor_hold: None,
            monitor_seen: 0,
            agent: None,
            agent_waiting: None,
            exchange: None,
            agent_history: Vec::new(),
            session_id: session_id(),
            request: None,
            revision_drafts: HashMap::new(),
            committed: None,
            mantra: mantra_cli::project_cli::locate_mantra().map_err(|e| e.to_string()),
            drafts: HashMap::new(),
            model_scroll: (0, 0),
            model_output: String::new(),
            stamps: HashMap::new(),
            changed_on_disk: Default::default(),
            disk_ticks: 0,
            fell_back: false,
            status: String::new(),
            status_kind: StateKind::Neutral,
            dirty: true,
            quit: false,
            help: false,
            help_scroll: 0,
            details_scroll: 0,
            size: (0, 0),
            version: env!("CARGO_PKG_VERSION"),
        };
        app.stamp_files(false);
        app.after_selection(None, true);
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

    /// Records every watched file as it is now; `again` forgets what was recorded first (a
    /// re-read), otherwise only files not seen before are recorded (an open).
    fn stamp_files(&mut self, again: bool) {
        if again {
            self.stamps.clear();
            self.changed_on_disk.clear();
        }
        for file in self.opened.iter().flat_map(|e| e.watched_files()) {
            if let std::collections::hash_map::Entry::Vacant(slot) = self.stamps.entry(file) {
                if let Some(stamp) = Stamp::of(slot.key()) {
                    slot.insert(stamp);
                }
            }
        }
    }

    /// Whether a file the artifact at `index` was read from has changed since.
    pub fn entry_changed_on_disk(&self, index: usize) -> bool {
        !self.changed_on_disk.is_empty()
            && self.opened.get(index).is_some_and(|e| {
                e.watched_files()
                    .iter()
                    .any(|f| self.changed_on_disk.contains(f))
            })
    }

    /// Looks at every watched file: one whose size or time moved is read, and one whose
    /// content differs from what was read is marked. Nothing is re-read into the views: what
    /// is shown stays what was read until `refresh`. True when a file was newly found changed.
    pub fn check_disk(&mut self) -> bool {
        let mut found = Vec::new();
        for (file, stamp) in &mut self.stamps {
            if self.changed_on_disk.contains(file) {
                continue;
            }
            let now = std::fs::metadata(file).ok();
            let same_look = now
                .as_ref()
                .is_some_and(|m| m.len() == stamp.len && m.modified().ok() == stamp.modified);
            if same_look {
                continue;
            }
            match std::fs::read(file) {
                Ok(bytes) if Stamp::hash(&bytes) == stamp.hash => {
                    // Rewritten with the same bytes: nothing shown is out of date.
                    if let Some(metadata) = now {
                        stamp.len = metadata.len();
                        stamp.modified = metadata.modified().ok();
                    }
                }
                _ => found.push(file.clone()),
            }
        }
        if found.is_empty() {
            return false;
        }
        found.sort();
        let names: Vec<String> = found
            .iter()
            .map(|f| {
                f.file_name()
                    .map(|n| n.to_string_lossy().into_owned())
                    .unwrap_or_else(|| f.display().to_string())
            })
            .collect();
        self.changed_on_disk.extend(found);
        self.set_status(
            format!(
                "{} changed on disk; what is shown is what was read: `refresh` (r) re-reads",
                names.join(", ")
            ),
            StateKind::Warn,
        );
        true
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

    /// Whether the strip under the plot is a comparison's table.
    pub fn strip_is_comparison(&self) -> bool {
        matches!(self.view, MainView::Compare(_)) && self.comparison.is_some()
    }

    /// The mark of an opened entry: `A` for the reference, `B`, `C`, ... for the candidates.
    pub fn mark_letter(&self, index: usize) -> Option<char> {
        let (project, attempt) = self.opened.get(index)?.project_run()?;
        let position = self
            .marks
            .iter()
            .position(|(p, a)| p == project && a == attempt)?;
        char::from_u32('A' as u32 + position as u32)
    }

    /// The role beside a mark in the run list: the reference, the candidate the comparison
    /// shows, or a candidate.
    pub fn mark_role(&self, index: usize) -> &'static str {
        let Some((project, attempt)) = self.opened.get(index).and_then(|e| e.project_run()) else {
            return "";
        };
        if self
            .marks
            .first()
            .is_some_and(|(p, a)| p == project && a == attempt)
        {
            return "ref";
        }
        let shown = self.comparison.as_ref().is_some_and(|state| {
            state.project == project
                && state
                    .candidate_result()
                    .is_some_and(|c| c.attempt_id == attempt)
        });
        if shown {
            "shown"
        } else {
            "cand"
        }
    }

    /// Builds the comparison of the marked runs and shows it.
    fn build_comparison(&mut self) -> Result<String, String> {
        let (project_dir, attempts) = self.marked_runs()?;
        let store = Store::open(&project_dir).map_err(|e| format!("compare: {e}"))?;
        let comparison =
            project::compare(&store, &attempts[0], &attempts[1..], None, &self.recorder())
                .map_err(|e| format!("compare: {e}"))?;
        let status = format!(
            "compared {} with {}: ranking {}, uncertainty {}",
            attempts[1..].join(", "),
            attempts[0],
            views::compare::verdict_word(&comparison.ranking),
            views::compare::uncertainty_word(&comparison.uncertainty),
        );
        // Where `compare clear` goes back to: the run and view this started from, or those
        // an earlier comparison started from.
        let origin = match &self.comparison {
            Some(state) => state.origin,
            None => (
                self.selected,
                if matches!(self.view, MainView::Compare(_)) {
                    self.default_view()
                } else {
                    self.view
                },
                self.focus,
            ),
        };
        self.comparison = Some(ComparisonState {
            project: project_dir,
            comparison,
            candidate: 1,
            recorded: None,
            decided: None,
            decided_detail: None,
            built_from: self.marks.clone(),
            origin,
            left_at: None,
        });
        self.view = MainView::Compare(CompareView::Estimates);
        self.focus = Focus::Plot;
        self.plot_cursor = 0;
        self.events_cursor = 0;
        self.details_scroll = 0;
        Ok(status)
    }

    /// Back to the comparison as it was left: the same candidate, view and cursors.
    fn return_to_comparison(&mut self) -> Result<String, String> {
        let Some(state) = &mut self.comparison else {
            return Err("compare: no comparison is shown; `compare` first".into());
        };
        let (view, plot_cursor, events_cursor) =
            state
                .left_at
                .take()
                .unwrap_or((CompareView::Estimates, 0, 0));
        let pair = state.pair();
        self.view = MainView::Compare(view);
        self.focus = Focus::Plot;
        self.plot_cursor = plot_cursor;
        self.events_cursor = events_cursor;
        Ok(format!("back to the comparison: {pair}"))
    }

    /// `report [--full] [PATH]`: the diagnostic record of this screen, shown or written.
    fn report_command(&mut self, argument: &str) -> Result<String, String> {
        let words =
            crate::command::split_arguments(argument).map_err(|e| format!("report: {e}"))?;
        let full = words.iter().any(|w| w == "--full");
        let rest: Vec<&String> = words.iter().filter(|w| *w != "--full").collect();
        let form = if full {
            "full: paths, subject ids and the replay script are in it"
        } else {
            "paths are file names, subject ids and typed text withheld"
        };
        match rest.as_slice() {
            [] => {
                self.report = Some((crate::diagnostic::text(self, full), full, 0));
                Ok(format!(
                    "this is what `report PATH` writes ({form}); y copies it, f toggles the full form, Esc closes"
                ))
            }
            [path] => {
                let path = expand_home(path);
                let text = crate::diagnostic::text(self, full);
                std::fs::write(&path, &text)
                    .map_err(|e| format!("report: write {}: {e}", path.display()))?;
                Ok(format!(
                    "wrote the diagnostic record to {} ({} commands; {form})",
                    path.display(),
                    self.journal.len()
                ))
            }
            _ => Err("report: [--full] and at most one PATH".into()),
        }
    }

    fn recorder(&self) -> Recorder {
        self.fixed_recorder.clone().unwrap_or_else(|| Recorder {
            agent: Agent {
                frontend: "mantra-ui".into(),
                user: std::env::var("USER").ok().filter(|u| !u.is_empty()),
            },
            recorded_at: mantra_api::bundle::format_utc_rfc3339(std::time::SystemTime::now()),
        })
    }

    /// The project the figure commands read: the selected project run's, else `--project`.
    fn figure_project(&self) -> Result<PathBuf, String> {
        if let Some(state) = &self.figures {
            return Ok(state.project.clone());
        }
        self.selected_entry()
            .and_then(|e| e.project_run())
            .map(|(p, _)| p.to_path_buf())
            .or_else(|| self.project.clone())
            .ok_or_else(|| "figures: open a project run or start with --project".into())
    }

    /// Shows the figure at `state.index`, reading its recorded specification.
    fn show_figure(&mut self, mut state: FigureState) -> Result<String, String> {
        let store = Store::open(&state.project).map_err(|e| format!("figure: {e}"))?;
        let (label, id) = state
            .entries
            .get(state.index)
            .cloned()
            .ok_or("figure: nothing to show")?;
        let position = format!("{}/{}", state.index + 1, state.entries.len());
        let Some(id) = id else {
            state.figure = None;
            self.figures = Some(state);
            return Ok(format!(
                "{label} ({position}) has no figure yet: `plotset render` draws it"
            ));
        };
        let manifest = store.figure(&id).map_err(|e| format!("figure: {e}"))?;
        let bytes = store
            .read_object(&manifest.spec)
            .map_err(|e| format!("figure: {e}"))?;
        let figure = plot::read_figure(&bytes, mantra_api::plot_render::SUPPORTED_CAPABILITIES)
            .map_err(|e| format!("figure: {e}"))?;
        let status = format!(
            "{label} ({position}): {} {}, {}",
            manifest.short_id(),
            manifest.lifecycle.word(),
            manifest.title
        );
        state.figure = Some((figure, manifest));
        self.figures = Some(state);
        self.view = MainView::Figure;
        self.focus = Focus::Plot;
        self.plot_cursor = 0;
        Ok(status)
    }

    /// The draft of the selected artifact's model file, where one is being edited.
    pub fn draft(&self) -> Option<&Draft> {
        let path = self.draft_key()?;
        self.drafts.get(&path)
    }

    /// The selected project run's project, revision and view.
    pub fn selected_revision(&self) -> Option<(PathBuf, String, String)> {
        match self.selected_entry()? {
            Opened::Bundle(b) => match (&b.origin, &b.data_cut) {
                (crate::open::BundleOrigin::ProjectRun { project, .. }, Some(cut)) => Some((
                    project.clone(),
                    cut.revision_id.clone(),
                    cut.view_id.clone(),
                )),
                _ => None,
            },
            _ => None,
        }
    }

    /// The key of the selected artifact's draft: its model file, or a project run's revision
    /// draft.
    fn draft_key(&self) -> Option<PathBuf> {
        match self.selected_entry()?.model_file() {
            Some(path) => Some(path.to_path_buf()),
            None => {
                let (project, revision, _) = self.selected_revision()?;
                self.revision_drafts.get(&(project, revision)).cloned()
            }
        }
    }

    /// The model package the model view shows: the draft where one is being edited, else the
    /// selected artifact's own.
    pub fn shown_model(&self) -> Option<&mantra_api::model::ModelPackage> {
        match self.draft() {
            Some(draft) => Some(&draft.entry.model),
            None => self.selected_entry().and_then(|e| e.model()),
        }
    }

    /// The draft's state in a word, for the model view's corner; `None` where nothing is edited.
    pub fn draft_word(&self) -> Option<String> {
        self.draft().map(|draft| draft.word())
    }

    /// The draft page of the model view.
    pub fn draft_text(&self) -> String {
        match self.draft() {
            Some(draft) => draft.text(),
            None => "no draft: an edit starts one (`model set-parameter ID --value X`, or any `mantra model` leaf; `model kinds` and `model templates` list what there is)".into(),
        }
    }

    /// The model file the selected artifact's edits are saved to, or why it has none.
    fn editable_model(&self) -> Result<PathBuf, String> {
        if let Some(key) = self.draft_key() {
            return Ok(key);
        }
        if self.selected_revision().is_some() {
            return Err("model: a project run's model is a recorded revision: `model revise` starts a draft of it, which `model commit` records as a new revision".into());
        }
        match self.selected_entry() {
            Some(entry) => entry.model_file().map(Path::to_path_buf).ok_or_else(|| {
                if entry.model().is_some() {
                    format!(
                        "model: the model of a {} is a run's record and is not edited; open the model file itself",
                        entry.kind_word()
                    )
                } else {
                    format!(
                        "model: the selected artifact ({}) carries no model package",
                        entry.kind_word()
                    )
                }
            }),
            None => Err("model: nothing is opened; `model new PATH` starts a model".into()),
        }
    }

    /// `model ...`: the selected model as text, or an edit of its draft. A word that is not
    /// the workspace's own is a `mantra model` leaf, run by the CLI's own command.
    fn model_command(&mut self, argument: &str) -> Result<String, String> {
        let words = crate::command::split_arguments(argument).map_err(|e| format!("model: {e}"))?;
        let first = words.first().map(String::as_str).unwrap_or("");
        match first {
            "" | "listing" | "show" => self.show_model(ModelView::Listing),
            "map" => self.show_model(ModelView::Map),
            "output" => {
                self.view = MainView::Model(ModelView::Output);
                self.model_scroll = (0, 0);
                Ok("model output: what the last `mantra model` leaf printed".into())
            }
            "draft" | "diff" => {
                self.editable_model()?;
                self.show_model(ModelView::Draft)
            }
            "revise" => {
                let (project, revision, _) = self.selected_revision().ok_or(
                    "model revise: the selected artifact is not a project run; a model file is edited as it is (`model LEAF ...`)",
                )?;
                if !self
                    .revision_drafts
                    .contains_key(&(project.clone(), revision.clone()))
                {
                    let store = mantra_api::project::Store::open(&project)
                        .map_err(|e| format!("model revise: {e}"))?;
                    let bytes = store
                        .revision(&revision)
                        .and_then(|r| mantra_api::project::revision_bytes(&store, &r))
                        .map_err(|e| format!("model revise: {e}"))?;
                    let draft = Draft::from_revision(&project, &revision, &bytes)
                        .map_err(|e| format!("model revise: {e}"))?;
                    let key = draft.path.clone();
                    self.drafts.insert(key.clone(), draft);
                    self.revision_drafts
                        .insert((project, revision.clone()), key);
                }
                self.show_model(ModelView::Draft)?;
                Ok(format!(
                    "model revise: a draft of revision {revision}; edit it with `model LEAF ...`, then `model commit` records it (the run itself is never edited)"
                ))
            }
            "commit" => {
                let path = self.editable_model()?;
                let mut note = None;
                let mut name = None;
                let mut rest = words.iter().skip(1);
                while let Some(word) = rest.next() {
                    match word.as_str() {
                        "--note" => note = rest.next().cloned(),
                        "--name" => name = rest.next().cloned(),
                        other => {
                            return Err(format!(
                                "model commit: `{other}` is neither --note TEXT nor --name NAME"
                            ))
                        }
                    }
                }
                let draft = self
                    .drafts
                    .get(&path)
                    .ok_or("model commit: no draft: `model revise` on a project run first")?;
                let Some((project, source)) = draft.revision.clone() else {
                    return Err("model commit: a model file's draft is saved (`model save`); a project run's revision draft (`model revise`) is committed".into());
                };
                if draft.steps.is_empty() {
                    return Err("model commit: the draft has no edits: nothing to record".into());
                }
                let operations = draft
                    .operations()
                    .map_err(|e| format!("model commit: {e}"))?;
                let count = operations.len();
                let store = mantra_api::project::Store::open(&project)
                    .map_err(|e| format!("model commit: {e}"))?;
                let revision = mantra_api::project::transform_model(
                    &store,
                    &source,
                    operations,
                    note,
                    &self.recorder(),
                )
                .map_err(|e| format!("model commit: refused, nothing recorded: {e}"))?;
                if let Some(name) = &name {
                    store
                        .set_ref(
                            name,
                            mantra_api::project::RefTarget {
                                kind: mantra_api::project::RefKind::Revision,
                                id: revision.revision_id.clone(),
                            },
                        )
                        .map_err(|e| {
                            format!(
                                "model commit: recorded {}, but naming it {name} failed: {e}",
                                revision.revision_id
                            )
                        })?;
                }
                let view = self
                    .selected_revision()
                    .map(|(_, _, view)| view)
                    .unwrap_or_default();
                self.drafts.remove(&path);
                self.revision_drafts.retain(|_, key| key != &path);
                self.committed = Some((project, revision.revision_id.clone(), view));
                self.view = MainView::Model(ModelView::Listing);
                Ok(format!(
                    "model commit: recorded revision {}{} (transformed from {source} by {count} operations, through the compile gate); `fit revision` fits it on the run's data view",
                    revision.revision_id,
                    name.map(|n| format!(" as {n}")).unwrap_or_default()
                ))
            }
            // The draft's status and intent review (issue #336): the CLI's own leaves, read on
            // the draft where there is one, as text unless a format is asked for.
            "status" | "review" => {
                let path = self.editable_model()?;
                let mut rest: Vec<String> = words.iter().skip(1).cloned().collect();
                if !rest.iter().any(|w| w.starts_with("--format")) {
                    rest.extend(["--format".to_string(), "text".to_string()]);
                }
                let on_draft = self.drafts.contains_key(&path);
                let printed = match self.drafts.get(&path) {
                    Some(draft) => draft.read(first, &rest),
                    None => {
                        let mut argv = vec![first.to_string(), path.display().to_string()];
                        argv.extend(rest);
                        crate::draft::run_model_leaf(&argv)
                    }
                }
                .map_err(|e| format!("model {first}: {e}"))?;
                self.model_output = printed;
                self.view = MainView::Model(ModelView::Output);
                self.focus = Focus::Plot;
                self.model_scroll = (0, 0);
                Ok(format!(
                    "model {first}: what `mantra model {first}` says of {}",
                    if on_draft { "the draft" } else { "the file" }
                ))
            }
            "kinds" | "templates" | "explain" => {
                let mut words = words.clone();
                // `explain` reads as text here unless a format is asked for.
                if first == "explain" && !words.iter().any(|w| w.starts_with("--format")) {
                    words.extend(["--format".to_string(), "text".to_string()]);
                }
                self.model_output = crate::draft::run_model_leaf(&words)
                    .map_err(|e| format!("model {first}: {e}"))?;
                self.view = MainView::Model(ModelView::Output);
                self.focus = Focus::Plot;
                self.model_scroll = (0, 0);
                Ok(format!("model {first}: what `mantra model {first}` prints"))
            }
            "new" => {
                let printed =
                    crate::draft::run_model_leaf(&words).map_err(|e| format!("model new: {e}"))?;
                let path = words
                    .iter()
                    .skip(1)
                    .find(|w| !w.starts_with("--"))
                    .cloned()
                    .unwrap_or_default();
                self.model_output = printed;
                self.run_command("open", &crate::command::escape_word(&path))?;
                Ok(format!("model new: wrote and opened {path}"))
            }
            "check" => {
                let path = self.editable_model()?;
                // The draft is what is checked, where there is one.
                let report = match self.drafts.get_mut(&path) {
                    Some(draft) => draft
                        .apply(&words, argument)
                        .map(|(report, _)| report.to_string()),
                    None => crate::draft::run_model_leaf(&[
                        "check".to_string(),
                        path.display().to_string(),
                    ]),
                }
                .map_err(|e| format!("model check: {e}"))?;
                let value = serde_json::from_str::<serde_json::Value>(&report).ok();
                let said = match &value {
                    Some(v) if v["compiles"] == true => {
                        let notices = v["notices"].as_array().map_or(0, Vec::len);
                        format!(
                            "model check: {} compiles{}",
                            if self.drafts.contains_key(&path) {
                                "the draft"
                            } else {
                                "the file"
                            },
                            if notices == 0 {
                                ", no notices".to_string()
                            } else {
                                format!(", {notices} notice(s) on the output page (`model output`)")
                            }
                        )
                    }
                    Some(v) => format!(
                        "model check: {} does not compile: {}",
                        if self.drafts.contains_key(&path) {
                            "the draft"
                        } else {
                            "the file"
                        },
                        v["compile_error"].as_str().unwrap_or("see the output page")
                    ),
                    None => "model check: its report is on the output page".to_string(),
                };
                self.model_output = value
                    .and_then(|v| serde_json::to_string_pretty(&v).ok())
                    .unwrap_or(report);
                // The draft page stays where there is one; the full report is a page away.
                if !self.drafts.contains_key(&path) {
                    self.view = MainView::Model(ModelView::Output);
                    self.model_scroll = (0, 0);
                }
                Ok(said)
            }
            "undo" => {
                let path = self.editable_model()?;
                let draft = self
                    .drafts
                    .get_mut(&path)
                    .ok_or("model undo: no draft: nothing was edited")?;
                let typed = draft.undo().map_err(|e| format!("model undo: {e}"))?;
                let left = draft.steps.len();
                self.view = MainView::Model(ModelView::Draft);
                Ok(format!(
                    "undid the last edit, `model {typed}`; {left} {} left in the draft",
                    if left == 1 { "edit" } else { "edits" }
                ))
            }
            "revert" => {
                let path = self.editable_model()?;
                let draft = self
                    .drafts
                    .get_mut(&path)
                    .ok_or("model revert: no draft: nothing was edited")?;
                let count = draft.revert().map_err(|e| format!("model revert: {e}"))?;
                self.view = MainView::Model(ModelView::Draft);
                Ok(format!(
                    "reverted {count} edits: the draft is the file as read"
                ))
            }
            "save" => {
                let path = self.editable_model()?;
                let to = match words.len() {
                    1 => None,
                    2 => Some(expand_home(&words[1])),
                    _ => return Err("model save: at most one PATH".into()),
                };
                let draft = self
                    .drafts
                    .get_mut(&path)
                    .ok_or("model save: no draft: the file is as it was read")?;
                let edits = draft.steps.len();
                let hash = draft.entry.model_semantic_hash.clone().unwrap_or_default();
                let compiles = draft.entry.compile_error.is_none();
                let written = draft
                    .save(to.as_deref())
                    .map_err(|e| format!("model save: {e}"))?;
                let state = if compiles {
                    format!("compiles, semantic hash {}", views::short_hash(&hash))
                } else {
                    "does not compile yet".to_string()
                };
                if written == path {
                    // The draft is the file now: the artifact is read again from it.
                    self.drafts.remove(&path);
                    self.run_command("refresh", "")?;
                    Ok(format!(
                        "saved {edits} {} to {} ({state}); written as `mantra model` writes a package, so the file's layout may differ from before while its content is the draft's",
                        if edits == 1 { "edit" } else { "edits" },
                        written.display()
                    ))
                } else {
                    Ok(format!(
                        "wrote the draft to {} ({state}); {} keeps its {edits} unsaved edits",
                        written.display(),
                        path.display()
                    ))
                }
            }
            "reload" => {
                let path = self.editable_model()?;
                let dropped = self.drafts.remove(&path).map_or(0, |d| d.steps.len());
                self.run_command("refresh", "")?;
                Ok(format!(
                    "re-read {}; {dropped} draft edits dropped",
                    path.display()
                ))
            }
            _ => {
                // An editing leaf of `mantra model`, on the draft.
                let path = self.editable_model()?;
                if !self.drafts.contains_key(&path) {
                    let draft = Draft::start(&path).map_err(|e| format!("model {first}: {e}"))?;
                    self.drafts.insert(path.clone(), draft);
                }
                let draft = self.drafts.get_mut(&path).expect("inserted above");
                let outcome = draft.apply(&words, argument);
                let edits = draft.steps.len();
                let (report, applied) = match outcome {
                    Ok(outcome) => outcome,
                    Err(error) => {
                        // A draft that was started for a refused edit is no draft.
                        if edits == 0 {
                            self.drafts.remove(&path);
                        }
                        self.place_cursor_at_error(&error, &words);
                        return Err(format!("model {first}: {error}"));
                    }
                };
                self.view = MainView::Model(ModelView::Draft);
                self.focus = Focus::Plot;
                self.model_scroll = (0, 0);
                let operations = report["operations"].as_array().map_or(0, Vec::len);
                let changes = report["diff"]["changes"].as_array().map_or(0, Vec::len);
                let state = match report["compile_error"].as_str() {
                    None => format!(
                        "the draft compiles (semantic hash {})",
                        views::short_hash(report["semantic_hash"].as_str().unwrap_or_default())
                    ),
                    Some(reason) => format!("the draft does not compile yet: {reason}"),
                };
                Ok(if applied {
                    format!(
                        "{first}: {operations} operations, {changes} changes; {state}; {edits} edits not saved (`model save`)"
                    )
                } else {
                    format!("{first} --dry-run: {operations} operations, {changes} changes; {state}; the draft is unchanged")
                })
            }
        }
    }

    /// Where an edit's refusal names a column of an expression, the palette's cursor goes to
    /// that column of the expression as it is typed.
    fn place_cursor_at_error(&mut self, error: &str, words: &[String]) {
        let Some(column) = error
            .split("column ")
            .nth(1)
            .and_then(|rest| {
                rest.split(|c: char| !c.is_ascii_digit())
                    .next()
                    .and_then(|digits| digits.parse::<usize>().ok())
            })
            .filter(|column| *column >= 1)
        else {
            return;
        };
        let expression = words
            .iter()
            .position(|w| w == "--expression")
            .and_then(|i| words.get(i + 1));
        let Some(start) = expression.and_then(|e| self.palette.input.find(e.as_str())) else {
            return;
        };
        let offset: usize = self.palette.input[start..]
            .chars()
            .take(column - 1)
            .map(char::len_utf8)
            .sum();
        self.palette.cursor = (start + offset).min(self.palette.input.len());
    }

    /// Shows a page of the model view. The map is projected here once so a model that does
    /// not compile is refused in the status line as well as in the panel.
    fn show_model(&mut self, view: ModelView) -> Result<String, String> {
        self.view_available(MainView::Model(view))?;
        self.view = MainView::Model(view);
        self.focus = Focus::Plot;
        self.model_scroll = (0, 0);
        if view == ModelView::Map {
            let model = self.shown_model().ok_or("model: no model package")?;
            let map = mantra_api::authoring::model_map::project(model)
                .map_err(|e| format!("model map: {e}"))?;
            return Ok(format!(
                "model map: {} nodes, {} relations, {} not drawn; row source -> column target",
                map.nodes.len(),
                map.relations.len(),
                map.omissions.len()
            ));
        }
        Ok(format!(
            "{}: {}",
            MainView::Model(view).word(),
            self.selected_entry().map(|e| e.name()).unwrap_or_default()
        ))
    }

    /// `plotset NAME`: a plotset's plots in turn, each as its current figure; `plotset NAME
    /// render` draws the plotset first, recording the figures that changed.
    fn plotset_command(&mut self, argument: &str) -> Result<String, String> {
        let mut words = argument.split_whitespace();
        let name = words
            .next()
            .ok_or("plotset: name a plotset (an id or ref name)")?;
        let render = match words.next() {
            None => false,
            Some("render") => true,
            Some(other) => return Err(format!("plotset: `{other}` is not `render`")),
        };
        let project_dir = self.figure_project()?;
        let store = Store::open(&project_dir).map_err(|e| format!("plotset: {e}"))?;
        let id = store.resolve(name).map_err(|e| format!("plotset: {e}"))?;
        let plotset = store.plotset(&id).map_err(|e| format!("plotset: {e}"))?;
        let mut rendered = String::new();
        if render {
            let quiet = Quiet {
                warnings: std::cell::RefCell::new(Vec::new()),
            };
            let report = mantra_cli::figure_cli::render_plotset(
                &quiet,
                &store,
                &id,
                &mantra_cli::figure_cli::RenderOptions {
                    plots: Vec::new(),
                    theme_patches: Vec::new(),
                    export_dir: None,
                    force: false,
                },
                &self.recorder(),
            )
            .map_err(|e| format!("plotset render: {e:#}"))?;
            rendered = format!(
                "; rendered: {} written, {} unchanged, {} failed",
                report.written, report.unchanged, report.failed
            );
        }
        let mut entries = Vec::new();
        for plot in &plotset.plots {
            let current = project::figures::current_figure(&store, &plotset.name, &plot.name)
                .map_err(|e| format!("plotset: {e}"))?;
            entries.push((plot.name.clone(), current.map(|f| f.figure_id)));
        }
        let status = self.show_figure(FigureState {
            project: project_dir,
            plotset: Some(plotset.name.clone()),
            entries,
            index: 0,
            figure: None,
        })?;
        Ok(format!("plotset {}{rendered}; {status}", plotset.name))
    }

    /// `figure ID`: one project figure by ref, id or short id; `figure next|prev` steps through
    /// an opened plotset.
    fn figure_command(&mut self, argument: &str) -> Result<String, String> {
        match argument {
            "next" | "prev" | "previous" => {
                let mut state = self
                    .figures
                    .clone()
                    .ok_or("figure next: open a plotset first (`plotset NAME`)")?;
                let n = state.entries.len().max(1);
                state.index = if argument == "next" {
                    (state.index + 1) % n
                } else {
                    (state.index + n - 1) % n
                };
                self.show_figure(state)
            }
            "" => Err("figure: give a figure ref, id or short id, or next|prev".into()),
            text => {
                let project_dir = self.figure_project()?;
                let store = Store::open(&project_dir).map_err(|e| format!("figure: {e}"))?;
                let id = project::figures::resolve_figure(&store, text)
                    .map_err(|e| format!("figure: {e}"))?;
                let short = mantra_api::plot::short_figure_id(&id);
                self.show_figure(FigureState {
                    project: project_dir,
                    plotset: None,
                    entries: vec![(short, Some(id))],
                    index: 0,
                    figure: None,
                })
            }
        }
    }

    /// `export PATH`: the shown figure's recorded export in the format the extension names.
    fn export_command(&mut self, argument: &str) -> Result<String, String> {
        let (_, manifest) = self
            .figures
            .as_ref()
            .and_then(|f| f.figure.as_ref())
            .ok_or("export: show a project figure first (`figure ID` or `plotset NAME`)")?;
        let path = PathBuf::from(argument.trim());
        let format = match path.extension().and_then(|e| e.to_str()) {
            Some("svg") => plot::RenderFormat::Svg,
            Some("png") => plot::RenderFormat::Png,
            Some("html") => plot::RenderFormat::Html,
            _ => return Err("export: give a path ending in .svg, .png or .html".into()),
        };
        let project_dir = self.figure_project()?;
        let store = Store::open(&project_dir).map_err(|e| format!("export: {e}"))?;
        let export = mantra_cli::figure_cli::export(&store, &manifest.figure_id, format, &path)
            .map_err(|e| format!("export: {e:#}"))?;
        Ok(format!(
            "exported {} to {} ({})",
            manifest.short_id(),
            path.display(),
            export.digest
        ))
    }

    /// The marked runs as one project and its attempt ids, the reference first.
    fn marked_runs(&self) -> Result<(PathBuf, Vec<String>), String> {
        let Some((project, _)) = self.marks.first() else {
            return Err("compare: mark two project runs first (m, or `mark`)".into());
        };
        if self.marks.len() < 2 {
            return Err("compare: one run is marked; mark a candidate too".into());
        }
        if self.marks.iter().any(|(p, _)| p != project) {
            return Err("compare: the marked runs are in different projects".into());
        }
        Ok((
            project.clone(),
            self.marks.iter().map(|(_, a)| a.clone()).collect(),
        ))
    }

    /// The plot of a comparison view, from the comparison record. The estimates and the
    /// spectra draw every compared candidate beside the reference, each named by its letter;
    /// the subject terms are a difference against the reference, so they draw the candidate
    /// the table shows.
    fn comparison_figure(&self, view: CompareView) -> Option<Figure> {
        let state = self.comparison.as_ref()?;
        let view = match view {
            CompareView::Estimates => plot::project_comparison::ComparisonView::Estimates,
            CompareView::Spectrum => plot::project_comparison::ComparisonView::Spectrum,
            CompareView::Subjects => plot::project_comparison::ComparisonView::Subjects,
        };
        plot::project_comparison::comparison_figure(&state.comparison, view, state.candidate).ok()
    }

    /// The rows of the strip and the subject of each, for the cursor and Enter.
    fn strip_subjects(&self) -> Vec<String> {
        if self.strip_is_comparison() {
            views::compare::rows(self)
                .2
                .into_iter()
                .map(|r| r.subject.unwrap_or_default())
                .collect()
        } else if self.strip_is_records() {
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
            .filter(|r| self.record_follows_endpoint(r, self.endpoint_filter()))
            .collect()
    }

    /// The endpoints the selected artifact's model declares, in its order, each with its
    /// declared unit (issue #423). Empty where the artifact carries no model.
    pub fn endpoints(&self) -> Vec<(String, Option<String>)> {
        self.selected_entry()
            .and_then(|e| e.model())
            .map(|m| {
                m.scientific_model
                    .endpoints
                    .iter()
                    .map(|e| (e.id.0.clone(), e.unit.as_ref().map(|u| u.symbol.clone())))
                    .collect()
            })
            .unwrap_or_default()
    }

    /// The selected endpoint's index among [`Self::endpoints`], where one is selected and the
    /// model declares it.
    fn endpoint_filter(&self) -> Option<usize> {
        let name = self.endpoint.as_ref()?;
        self.endpoints().iter().position(|(n, _)| n == name)
    }

    /// Whether every endpoint declares one and the same unit, so that they may share an axis.
    fn endpoints_share_a_unit(&self) -> bool {
        let endpoints = self.endpoints();
        let first = endpoints.first().and_then(|(_, u)| u.as_ref());
        first.is_some() && endpoints.iter().all(|(_, u)| u.as_ref() == first)
    }

    /// The endpoint the observation overlay draws (issue #423): the selected one; with every
    /// endpoint selected, every one where they declare one unit, else the first, so that two
    /// units never share an axis. `None` draws every endpoint.
    pub fn overlay_endpoint(&self) -> Option<usize> {
        if self.endpoints().len() < 2 {
            return None;
        }
        match self.endpoint_filter() {
            Some(k) => Some(k),
            None if self.endpoints_share_a_unit() => None,
            None => Some(0),
        }
    }

    /// Whether a record is shown under the endpoint `k`: a dose, a reset or a covariate always; an
    /// observation-class record when it is the endpoint's (a record naming none is the only
    /// endpoint's).
    fn record_follows_endpoint(&self, record: &EventRecord, k: Option<usize>) -> bool {
        let Some(k) = k else { return true };
        if !matches!(
            record.event,
            mantra_api::data::EventKind::Observation { .. }
                | mantra_api::data::EventKind::CensoredObservation { .. }
                | mantra_api::data::EventKind::MissingObservation
                | mantra_api::data::EventKind::ExcludedObservation { .. }
                | mantra_api::data::EventKind::AggregateObservation { .. }
        ) {
            return true;
        }
        let endpoints = self.endpoints();
        match &record.endpoint {
            Some(id) => endpoints.get(k).is_some_and(|(n, _)| *n == id.0),
            None => k == 0 && endpoints.len() == 1,
        }
    }

    /// A diagnostics report with only the records of endpoint `k` (every record for `None`).
    fn endpoint_diagnostics<'d>(
        &self,
        report: &'d mantra_api::engine::diagnostics::PopulationDiagnostics,
        k: Option<usize>,
    ) -> std::borrow::Cow<'d, mantra_api::engine::diagnostics::PopulationDiagnostics> {
        let Some(k) = k else {
            return std::borrow::Cow::Borrowed(report);
        };
        let endpoints = self.endpoints();
        let mut out = report.clone();
        out.residuals.retain(|r| match &r.endpoint {
            Some(id) => endpoints.get(k).is_some_and(|(n, _)| *n == id.0),
            None => endpoints.len() == 1,
        });
        std::borrow::Cow::Owned(out)
    }

    /// The overlay's y axis named for what it draws (issue #423): endpoint `k` by its declared
    /// id and unit; every endpoint by their one shared unit. Where the selection is every
    /// endpoint but their units differ, the note says why one is drawn.
    fn label_endpoint_axis(&self, figure: &mut Figure, k: Option<usize>) {
        let endpoints = self.endpoints();
        if endpoints.len() < 2 {
            if let Some((_, Some(unit))) = endpoints.first() {
                figure.y = mantra_api::plot::Scale::continuous("Observation")
                    .with_unit(Some(unit.clone()));
            }
            return;
        }
        match k {
            Some(k) => {
                let (id, unit) = &endpoints[k];
                figure.y = mantra_api::plot::Scale::continuous(id.clone()).with_unit(unit.clone());
                figure.title = format!("{} · {id}", figure.title);
                if self.endpoint_filter().is_none() {
                    figure.notes.push(format!(
                        "endpoint {id} only: the endpoints' units differ, and one axis never holds two (`endpoint NAME` or E chooses another)"
                    ));
                }
            }
            None => {
                let unit = endpoints[0].1.clone();
                figure.y = mantra_api::plot::Scale::continuous("Observation").with_unit(unit);
            }
        }
    }

    /// The selected events with only the overlay endpoint's observation-class records.
    fn overlay_events(
        &self,
        events: &mantra_api::data::CanonicalEventDocument,
    ) -> mantra_api::data::CanonicalEventDocument {
        let k = self.overlay_endpoint();
        let mut out = events.clone();
        out.records.retain(|r| self.record_follows_endpoint(r, k));
        out
    }

    /// The population predictions the selected artifact's diagnostics report carries, by
    /// subject and source row. The fit result has none of its own.
    fn population_predictions(&self) -> HashMap<(String, u64), f64> {
        self.selected_entry()
            .and_then(|e| e.diagnostics())
            .map(|report| {
                report
                    .residuals
                    .iter()
                    .filter_map(|r| {
                        r.pred
                            .map(|pred| ((r.subject.0.clone(), r.source_row as u64), pred))
                    })
                    .collect()
            })
            .unwrap_or_default()
    }

    /// The fit's subject predictions in the plot builders' form, each point joined to the
    /// population prediction the diagnostics report has for its record.
    fn subject_predictions(&self) -> Vec<plot::fit::SubjectPredictions> {
        let Some(population) = self
            .selected_entry()
            .and_then(|e| e.fit())
            .and_then(|f| f.population_evaluation.as_ref())
        else {
            return Vec::new();
        };
        let pred = self.population_predictions();
        // Endpoints are named by their declared id where several are drawn, so a line never joins
        // two (issue #423); only the overlay's endpoint is kept where it draws one.
        let endpoints = self.endpoints();
        let only = self.overlay_endpoint();
        let several = only.is_none()
            && population
                .subjects
                .iter()
                .any(|s| s.predictions.iter().any(|p| p.endpoint > 0));
        let name = |k: usize| match endpoints.get(k) {
            Some((id, _)) => id.clone(),
            None => format!("endpoint {} (no model opened to name it)", k + 1),
        };
        population
            .subjects
            .iter()
            .map(|s| plot::fit::SubjectPredictions {
                subject: s.subject.clone(),
                points: s
                    .predictions
                    .iter()
                    .filter(|p| only.is_none_or(|k| p.endpoint == k))
                    .map(|p| plot::fit::PredictedPoint {
                        time: p.time,
                        prediction: p.prediction,
                        observation: p.observation,
                        population_prediction: p
                            .source_row
                            .and_then(|row| pred.get(&(s.subject.clone(), row)).copied()),
                        record_state: p.record_state,
                        source_row: p.source_row,
                        endpoint: several.then(|| name(p.endpoint)),
                    })
                    .collect(),
            })
            .collect()
    }

    /// The individual and population predictions at a record, from the diagnostics report or,
    /// failing that, the fit's population evaluation (individual only).
    pub fn predictions_at(
        &self,
        subject: &str,
        source_row: u64,
    ) -> Option<(Option<f64>, Option<f64>)> {
        let entry = self.selected_entry()?;
        if let Some(record) = entry.diagnostics().and_then(|d| {
            d.residuals
                .iter()
                .find(|r| r.subject.0 == subject && r.source_row as u64 == source_row)
        }) {
            return Some((record.ipred, record.pred));
        }
        let population = entry.fit()?.population_evaluation.as_ref()?;
        let s = population.subjects.iter().find(|s| s.subject == subject)?;
        let p = s
            .predictions
            .iter()
            .find(|p| p.source_row == Some(source_row))?;
        Some((Some(p.prediction), None))
    }

    /// The plot the main panel shows now, as the terminal draws it: the flat view of the figure.
    pub fn plot_spec(&self) -> Option<PlotSpec> {
        self.plot_figure().map(|f| match self.labeller() {
            Some(labeller) => plot::flat(&labeller.display(&f).0),
            None => plot::flat(&f),
        })
    }

    /// The display labels in force (`labels`): the `greek` rules, spelled in ASCII where the
    /// terminal has no glyphs. `None` while they are off: ids are shown exactly.
    pub fn labeller(&self) -> Option<plot::Labeller> {
        self.labels
            .then(|| {
                plot::DisplayLabels::greek(!self.theme.glyphs)
                    .labeller()
                    .ok()
            })
            .flatten()
    }

    /// `id` as the view shows it.
    pub fn shown(&self, id: &str) -> String {
        match self.labeller() {
            Some(labeller) => labeller.show(id).0,
            None => id.to_string(),
        }
    }

    /// The figure the main panel shows now.
    pub fn plot_figure(&self) -> Option<Figure> {
        if self.view == MainView::Figure {
            return self
                .figures
                .as_ref()
                .and_then(|f| f.figure.as_ref())
                .map(|(figure, _)| figure.clone());
        }
        let entry = self.selected_entry()?;
        match self.view {
            MainView::Observations if self.trace_curves && !entry.output_traces().is_empty() => {
                Some(self.trace_profile(entry))
            }
            MainView::Observations => {
                let predictions = self.subject_predictions();
                let title = match entry.fit() {
                    Some(fit) => format!("Observations · {}", fit.objective_name()),
                    None => "Observations".to_string(),
                };
                let mut spec = match entry.events() {
                    Some(events) => {
                        // The fit's individual prediction of the selected subject, drawn over
                        // the document's own observations of the overlay's endpoint.
                        let fitted = plot::fit::observations_with_predictions(
                            &title,
                            &predictions,
                            self.subject.as_deref(),
                        );
                        plot::fit::overlay_predictions(
                            plot::timeline::observations_vs_time(
                                &self.overlay_events(events),
                                self.subject.as_deref(),
                            ),
                            &fitted,
                        )
                    }
                    None if !predictions.is_empty() => plot::fit::observations_with_predictions(
                        &title,
                        &predictions,
                        self.subject.as_deref(),
                    ),
                    None => {
                        // A diagnostics report alone: its observations with both predictions.
                        let diagnostics = self
                            .endpoint_diagnostics(entry.diagnostics()?, self.overlay_endpoint());
                        let mut spec = plot::diagnostics::observations_with_predictions(
                            &diagnostics,
                            self.subject.as_deref(),
                        );
                        spec.title = title;
                        spec
                    }
                };
                self.label_endpoint_axis(&mut spec, self.overlay_endpoint());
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
            MainView::Simulation => plot::simulation::simulated_observations(
                entry.simulation()?,
                self.subject.as_deref(),
                self.replicate,
                plot::GroupLayout::Panels,
            )
            .ok(),
            MainView::Residuals => Some(plot::diagnostics::residuals(
                &self.endpoint_diagnostics(entry.diagnostics()?, self.endpoint_filter()),
                self.residual,
                self.residual_axis,
                self.subject.as_deref(),
            )),
            MainView::Shrinkage => Some(plot::diagnostics::eta_shrinkage(entry.diagnostics()?)),
            MainView::Compare(view) => self.comparison_figure(view),
            MainView::Figure | MainView::Model(_) | MainView::Request | MainView::Agent => None,
        }
    }

    /// The observations view over the run's output traces (`curves trace`, issue #327): the
    /// selected subject's profile with every curve the traces hold, each named by its context,
    /// built by the same builder as `mantra plot observations --curve-source trace`. Without a
    /// subject, or where the builder refuses, the observations alone with the reason.
    fn trace_profile(&self, entry: &Opened) -> Figure {
        let events = entry.events();
        let refused = |reason: String| {
            let mut figure = match events {
                Some(events) => {
                    plot::timeline::observations_vs_time(events, self.subject.as_deref())
                }
                None => plot::Figure::new(
                    "Observations",
                    plot::Scale::continuous("Time"),
                    plot::Scale::continuous("Observation"),
                ),
            };
            figure.notes.push(format!("trace curves: {reason}"));
            figure
        };
        let (Some(events), Some(subject)) = (events, self.subject.as_ref()) else {
            return refused(if events.is_none() {
                "the run holds no events".into()
            } else {
                "select a subject to draw its curves".into()
            });
        };
        let fingerprint = match mantra_api::data::semantic_fingerprint(events) {
            Ok(f) => f,
            Err(e) => return refused(e.to_string()),
        };
        let traces = entry.output_traces();
        let mut curves: Vec<plot::profiles::Curve> = Vec::new();
        for (report, _) in traces {
            for curve in plot::profiles::Curve::ALL {
                if report.provenance.context == curve.context() && !curves.contains(&curve) {
                    curves.push(curve);
                }
            }
        }
        curves.sort();
        // The fitted-record points are left to the command (`--record-predictions`): the
        // terminal's legend holds three rows, and the two curves must be in it.
        let request = plot::profiles::ProfileRequest::new(vec![subject.clone()], curves);
        let sources = plot::profiles::ProfileSources {
            events,
            events_fingerprint: &fingerprint,
            diagnostics: entry.diagnostics().map(|d| (d, None)),
            traces: traces
                .iter()
                .map(|(report, digest)| plot::profiles::ProfileTrace {
                    report,
                    digest: Some(digest.clone()),
                    fit_bundle: None,
                })
                .collect(),
            objective: entry.fit().map(|f| f.objective_name()),
        };
        match plot::profiles::observation_profiles(&request, &sources) {
            Ok(figure) => figure,
            Err(reason) => refused(reason),
        }
    }

    /// The window a plot is drawn in: the time window where its x axis is time, else none.
    pub fn window_for(&self, spec: &PlotSpec) -> Option<(f64, f64)> {
        self.x_window.filter(|_| spec.x.label == "Time")
    }

    pub fn plot_cursor_for(&self, spec: &PlotSpec) -> Option<usize> {
        let count = views::plot::cursor_count(spec, self.window_for(spec));
        (count > 0).then(|| self.plot_cursor.min(count - 1))
    }

    pub fn cursor_point(&self) -> Option<views::plot::CursorPoint> {
        let spec = self.plot_spec()?;
        let cursor = self.plot_cursor_for(&spec)?;
        views::plot::cursor_point(&spec, self.window_for(&spec), cursor)
    }

    /// The time range of the plot shown, for the window keys.
    fn time_range(&self) -> Option<(f64, f64)> {
        let spec = self.plot_spec()?;
        if spec.x.label != "Time" {
            return None;
        }
        spec.bounds().map(|(x, _)| x)
    }

    fn kept(&self) -> Kept {
        Kept {
            subject: self.subject.clone(),
            replicate: self.replicate,
            window: self.x_window,
            view: self.view,
            record: self.current_record(),
        }
    }

    /// The strip's row as an identity, for a view that describes the record it is on.
    pub fn strip_record(&self) -> Option<(String, u64)> {
        self.current_record()
    }

    /// The strip's row as an identity: its subject and source row.
    fn current_record(&self) -> Option<(String, u64)> {
        let subject = self.strip_subjects().get(self.events_cursor).cloned()?;
        let row = self.strip_source_rows().get(self.events_cursor).copied()?;
        Some((subject, row))
    }

    /// Moves the strip and the plot cursor to `record` where the views have it, else to the
    /// first row.
    fn seek_record(&mut self, record: &Option<(String, u64)>) {
        self.events_cursor = 0;
        self.plot_cursor = 0;
        let Some((subject, row)) = record else {
            return;
        };
        let subjects = self.strip_subjects();
        let rows = self.strip_source_rows();
        let Some(index) = subjects
            .iter()
            .zip(&rows)
            .position(|(s, r)| s == subject && r == row)
        else {
            return;
        };
        self.events_cursor = index;
        if let Some(spec) = self.plot_spec() {
            if let Some(cursor) = views::plot::cursor_for_row(&spec, self.window_for(&spec), *row) {
                self.plot_cursor = cursor;
            }
        }
    }

    /// The view an artifact opens on.
    fn default_view(&self) -> MainView {
        match self.selected_entry() {
            Some(Opened::Progress(_)) => MainView::Monitor,
            Some(Opened::Model(_)) => MainView::Model(ModelView::Listing),
            Some(Opened::FitOutput(_)) => MainView::FitTrace,
            Some(Opened::Simulation(_)) => MainView::Simulation,
            Some(Opened::Diagnostics(_)) => MainView::Residuals,
            Some(e) if e.events().is_none() && e.simulation().is_some() => MainView::Simulation,
            Some(e) if e.events().is_none() && e.diagnostics().is_some() => MainView::Residuals,
            _ => MainView::Observations,
        }
    }

    /// Settles the views on the selected artifact. `kept` is what they showed before: the
    /// subject, the replicate, the view and the strip's record are put back where the artifact
    /// has them, and the time window where the artifact is the same one re-read (`moved` is
    /// false). What could not be kept is returned, each with its reason, for the status line.
    fn after_selection(&mut self, kept: Option<Kept>, moved: bool) -> Vec<String> {
        let mut notes = Vec::new();
        self.events_cursor = 0;
        self.plot_cursor = 0;
        self.monitor_hold = None;
        if moved {
            self.details_scroll = 0;
        }
        self.subject = None;
        self.replicate = None;
        self.x_window = None;
        self.dirty = true;
        let name = self
            .selected_entry()
            .map(|e| e.name())
            .unwrap_or_else(|| "the workspace".into());
        if let Some(kept) = &kept {
            if let Some(subject) = &kept.subject {
                if self.subjects().contains(subject) {
                    self.subject = Some(subject.clone());
                } else {
                    notes.push(format!(
                        "subject {subject} is not in {name}: every subject shown"
                    ));
                }
            }
            if let Some(replicate) = kept.replicate {
                if self.replicates().contains(&replicate) {
                    self.replicate = Some(replicate);
                } else {
                    notes.push(format!(
                        "replicate {replicate} is not in {name}: every replicate shown"
                    ));
                }
            }
            if let Some(window) = kept.window {
                if moved {
                    notes.push("the time window was dropped with the artifact".into());
                } else {
                    self.x_window = Some(window);
                }
            }
        }
        self.fell_back |= !notes.is_empty();
        if self.strip_is_comparison() {
            // The comparison stays on screen while the selection moves over the runs.
            return notes;
        }
        let default = self.default_view();
        self.view = match &kept {
            Some(k)
                if !matches!(k.view, MainView::Compare(_) | MainView::Figure)
                    && self.view_available(k.view).is_ok() =>
            {
                k.view
            }
            _ => default,
        };
        if let Some(kept) = &kept {
            self.seek_record(&kept.record);
        }
        notes
    }

    /// Runs a command for the palette, a key or a contextual action: the status line always
    /// says how it ended, and the journal keeps it. True when it ran.
    pub fn dispatch(&mut self, id: &str, argument: &str, source: &'static str) -> bool {
        self.fell_back = false;
        let result = self.run_command(id, argument);
        // Whatever the command opened is watched from now.
        self.stamp_files(false);
        let (ok, message) = match result {
            Ok(message) => (true, message),
            Err(message) => (false, message),
        };
        let kind = match (ok, id) {
            (false, _) => StateKind::Fail,
            (true, "cancel") => StateKind::Warn,
            (true, _) if self.fell_back => StateKind::Warn,
            (true, _) => StateKind::Ok,
        };
        self.set_status(message.clone(), kind);
        if self.journal.len() == JOURNAL_CAPACITY {
            self.journal.pop_front();
        }
        self.journal.push_back(JournalEntry {
            source,
            command: id.to_string(),
            argument: argument.to_string(),
            ok,
            message,
        });
        ok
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
            "plot" | "log" | "window" => match entry {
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
            "endpoint" => match entry {
                Some(e) if e.model().is_some_and(|m| m.scientific_model.endpoints.len() > 1) => {
                    Availability::Available
                }
                Some(e) if e.model().is_some() => unavailable("the model declares one endpoint"),
                Some(_) => unavailable("the selected artifact carries no model to name its endpoints"),
                None => unavailable("nothing is opened"),
            },
            "replicate" => match entry {
                Some(e) if e.simulation().is_some() => Availability::Available,
                Some(_) => unavailable("the selected artifact is not a simulation report"),
                None => unavailable("nothing is opened"),
            },
            "curves" => match entry {
                Some(e) if !e.output_traces().is_empty() => Availability::Available,
                Some(_) => unavailable("the selected run holds no output trace"),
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
            "mark" => match entry {
                Some(e) if e.project_run().is_some() => Availability::Available,
                Some(_) => unavailable("the selected artifact is not a project run"),
                None => unavailable("nothing is opened"),
            },
            "compare" => {
                // One mark is enough for `compare with`; the bare command says what it lacks.
                if self.comparison.is_some() || !self.marks.is_empty() {
                    Availability::Available
                } else {
                    unavailable("mark two project runs first (m)")
                }
            }
            "ask" => match (&self.agent, &self.agent_waiting) {
                (None, _) => unavailable("no agent: start the workspace with --agent CMD (or MANTRA_UI_AGENT); none is configured by default"),
                (Some(_), Some(_)) => unavailable("the agent is still answering; Esc stops it"),
                (Some(_), None) => Availability::Available,
            },
            "accept" | "reject" | "agent" => {
                if self.exchange.is_some() || self.agent_waiting.is_some() {
                    Availability::Available
                } else {
                    unavailable("the agent has not answered anything (`@TEXT` asks it)")
                }
            }
            "sync" | "retrieve" => {
                if self.selected_remote_job().is_some() {
                    Availability::Available
                } else {
                    unavailable("the selected artifact is not a job at another site (`submit --profile PATH`)")
                }
            }
            "request" | "set" | "unset" | "submit" => {
                if self.request.is_some() {
                    Availability::Available
                } else {
                    unavailable("no request: `fit` (or simulate, diagnostics, evaluate-population) on a model and its events first")
                }
            }
            "decide" => {
                if self.comparison.is_some() {
                    Availability::Available
                } else {
                    unavailable("no comparison is shown; `compare` first")
                }
            }
            _ => Availability::Available,
        }
    }

    /// The palette's rows beyond the commands: the opened artifacts the typed text names
    /// (choosing one selects it), or the paths the argument being typed could be.
    fn palette_extras(&self) -> Vec<crate::command::Suggestion> {
        use crate::command::{Suggestion, SuggestionKind};
        const ROWS: usize = 24;
        let (word, argument) = self.palette.parsed();
        if word.is_empty() {
            return Vec::new();
        }
        if let Some((start, partial)) = self.path_argument() {
            let input = &self.palette.input;
            let expanded = expand_home(&partial).to_string_lossy().into_owned();
            let Some(completion) = crate::command::complete_path(&expanded) else {
                return Vec::new();
            };
            let directory = match expanded.rfind('/') {
                Some(i) => &expanded[..=i],
                None => "",
            };
            return completion
                .matches
                .iter()
                .take(ROWS)
                .filter_map(|name| {
                    let path = format!("{directory}{name}");
                    let is_dir = std::path::Path::new(&path).is_dir();
                    let path = if is_dir { format!("{path}/") } else { path };
                    Suggestion::filling(
                        &word,
                        SuggestionKind::Path,
                        format!("{}{}", &input[..start], crate::command::escape_word(&path)),
                        format!("{path}  {}", if is_dir { "directory" } else { "file" }),
                    )
                })
                .collect();
        }
        // Artifacts: `select TEXT`, or text that is no command's word.
        let needle = if word == "select" {
            argument.to_lowercase()
        } else if crate::command::spec(&word).is_some() || !argument.is_empty() {
            return Vec::new();
        } else {
            word.to_lowercase()
        };
        self.opened
            .iter()
            .enumerate()
            .filter(|(_, entry)| {
                let name = entry.name().to_lowercase();
                needle.is_empty() || name.contains(&needle) || entry.kind_word().contains(&needle)
            })
            .take(ROWS)
            .filter_map(|(index, entry)| {
                let dot = self.theme.glyph("·", "-");
                Suggestion::filling(
                    "select",
                    SuggestionKind::Artifact,
                    format!("select {}", crate::command::escape_word(&entry.name())),
                    format!(
                        "{:03} {}  {} {dot} {}",
                        index + 1,
                        entry.name(),
                        entry.kind_word(),
                        entry.status_word()
                    ),
                )
            })
            .collect()
    }

    /// Where the path the palette is on starts in its input, and that path so far: the last
    /// word of a command whose argument there is a path.
    fn path_argument(&self) -> Option<(usize, String)> {
        let input = &self.palette.input;
        let trimmed = input.trim_start();
        let (word, rest) = trimmed.split_once(char::is_whitespace)?;
        let words: Vec<&str> = rest.split_whitespace().collect();
        let takes_path = match word {
            "open" | "bind" | "jobs" | "export" => true,
            "report" => !rest.trim().is_empty(),
            "model" => {
                matches!(words.first(), Some(&"save" | &"new"))
                    && (words.len() > 1 || rest.ends_with(char::is_whitespace))
                    && words.len() <= 2
            }
            _ => false,
        };
        if !takes_path {
            return None;
        }
        let (start, last) = crate::command::last_word(input);
        // The command word itself is not a path, nor is an option.
        if start < input.len() - rest.len() || last.starts_with("--") {
            return (word != "report").then(|| (input.len(), String::new()));
        }
        if word == "model" && words.len() == 1 && !rest.ends_with(char::is_whitespace) {
            return None;
        }
        Some((start, last))
    }

    pub fn refresh_palette(&mut self) {
        self.palette.extras = self.palette_extras();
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
                self.help_scroll = 0;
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
                // A path typed or pasted as it is on disk, spaces and all, is one path; anything
                // else is read as words, with quotes and backslashes.
                let words = if std::path::Path::new(argument).exists() {
                    vec![argument.to_string()]
                } else {
                    crate::command::split_arguments(argument).map_err(|e| format!("open: {e}"))?
                };
                let paths: Vec<PathBuf> = words.iter().map(|w| expand_home(w)).collect();
                if let Some(missing) = paths.iter().find(|p| !p.exists()) {
                    // A job's result that is not written yet is said to be one.
                    let job = self.opened.iter().find_map(|e| {
                        let (dir, files) = e.job()?;
                        let request = files.request.as_ref()?;
                        (Path::new(&request.result.path()) == missing.as_path())
                            .then(|| (dir.to_path_buf(), jobs::job_state(files)))
                    });
                    if let Some((dir, state)) = job {
                        let name = dir
                            .file_name()
                            .map(|n| n.to_string_lossy().into_owned())
                            .unwrap_or_default();
                        return Err(if state.is_terminal() {
                            format!(
                                "open: {} is the result job {name} was to write; it ended {} without writing it",
                                missing.display(),
                                state.word()
                            )
                        } else {
                            format!(
                                "open: {} will be the result of job {name}, which is {} and has not written it yet; `result` opens it once the job has ended",
                                missing.display(),
                                state.word()
                            )
                        });
                    }
                    return Err(format!(
                        "open: {} does not exist (a path with spaces takes quotes or a backslash before each space)",
                        missing.display()
                    ));
                }
                let before = self.opened.len();
                let kept = self.kept();
                self.opened.extend(open_paths(&paths));
                self.paths.extend(paths);
                self.stamp_files(false);
                self.selected = before.min(self.opened.len().saturating_sub(1));
                let notes = self.after_selection(Some(kept), true);
                Ok(with_notes(
                    format!("opened {} more", self.opened.len() - before),
                    &notes,
                ))
            }
            "bind" => self.bind_command(argument),
            "ask" => {
                let question = argument.trim();
                if question.is_empty() {
                    return Err("ask: a question is needed (`@TEXT`)".into());
                }
                let config = self.agent.clone().expect("available only with an agent");
                let screen = crate::diagnostic::typed(self, false);
                let reported = crate::diagnostic::reported(self);
                // Earlier exchanges, the one under review last.
                let history: Vec<crate::agent::Exchange> = self
                    .agent_history
                    .iter()
                    .chain(self.exchange.iter())
                    .cloned()
                    .collect();
                let table: Vec<(&'static str, Availability)> = COMMANDS
                    .iter()
                    .map(|c| (c.id, self.availability(c.id)))
                    .collect();
                let availability = |id: &str| {
                    table
                        .iter()
                        .find(|(c, _)| *c == id)
                        .map(|(_, a)| a.clone())
                        .unwrap_or(Availability::Available)
                };
                let request = crate::agent::request(
                    &self.session_id,
                    question,
                    screen,
                    &history,
                    reported,
                    &availability,
                );
                self.agent_waiting = Some(
                    crate::agent::Waiting::start(&config, &request)
                        .map_err(|e| format!("ask: {e}"))?,
                );
                self.view = MainView::Agent;
                self.model_scroll = (0, 0);
                Ok(format!(
                    "asked {}; its answer arrives on this page (Esc stops it); nothing it proposes runs until accepted",
                    config.name()
                ))
            }
            "agent" => {
                self.view = MainView::Agent;
                self.focus = Focus::Plot;
                self.model_scroll = (0, 0);
                Ok("the agent's last answer".into())
            }
            "accept" | "reject" => self.review_command(id, argument),
            "fit" | "simulate" | "diagnostics" | "evaluate-population" => {
                self.request_command(id, argument)
            }
            "request" => self.show_request("request"),
            "set" | "unset" => {
                let mut words =
                    crate::command::split_arguments(argument).map_err(|e| format!("{id}: {e}"))?;
                if words.is_empty() {
                    return Err(format!("{id}: an option is needed (--FLAG)"));
                }
                let flag = words.remove(0);
                let request = self
                    .request
                    .as_mut()
                    .expect("available only with a request");
                let said = if id == "set" {
                    request.set(&flag, words)
                } else {
                    if !words.is_empty() {
                        return Err("unset: one option at a time".into());
                    }
                    request.unset(&flag)
                }
                .map_err(|e| format!("{id}: {e}"))?;
                request.refresh();
                self.show_request(&said)
            }
            "submit" => self.submit_command(argument),
            "project" => {
                let words = crate::command::split_arguments(argument)
                    .map_err(|e| format!("project: {e}"))?;
                let leaf = words.first().cloned().unwrap_or_default();
                if matches!(
                    leaf.as_str(),
                    "submit" | "tune" | "tune-resume" | "run-pipeline"
                ) {
                    return Err(format!(
                        "project {leaf}: a submission is made from a request (`fit revision`, then `submit`), which previews it first"
                    ));
                }
                let mut argv = vec!["project".to_string()];
                argv.extend(words.iter().cloned());
                let printed =
                    crate::draft::run_cli(&argv).map_err(|e| format!("project {leaf}: {e}"))?;
                self.model_output = serde_json::from_str::<serde_json::Value>(&printed)
                    .ok()
                    .and_then(|v| serde_json::to_string_pretty(&v).ok())
                    .unwrap_or(printed);
                // A project the leaf names is the one `fit revision` and `jobs` use.
                if let Some(at) = words.iter().position(|w| w == "--project") {
                    if let Some(root) = words.get(at + 1) {
                        self.project = Some(expand_home(root));
                    }
                }
                self.view = MainView::Model(ModelView::Output);
                self.focus = Focus::Plot;
                self.model_scroll = (0, 0);
                Ok(format!(
                    "project {leaf}: what `mantra project {leaf}` printed is shown; `refresh` re-reads an opened project"
                ))
            }
            "select" => {
                let wanted = crate::command::split_arguments(argument)
                    .map_err(|e| format!("select: {e}"))?
                    .join(" ");
                if wanted.is_empty() {
                    return Err("select: an artifact's name or its number is needed".into());
                }
                let lower = wanted.to_lowercase();
                let exact: Vec<usize> = (0..self.opened.len())
                    .filter(|&i| self.opened[i].name() == wanted)
                    .collect();
                let index = match wanted.parse::<usize>() {
                    Ok(number) if exact.is_empty() => {
                        if number == 0 || number > self.opened.len() {
                            return Err(format!(
                                "select: there is no artifact {number}; the run list has {}",
                                self.opened.len()
                            ));
                        }
                        number - 1
                    }
                    _ => {
                        let matches: Vec<usize> = if exact.is_empty() {
                            (0..self.opened.len())
                                .filter(|&i| self.opened[i].name().to_lowercase().contains(&lower))
                                .collect()
                        } else {
                            exact
                        };
                        match matches.as_slice() {
                            [] => return Err(format!("select: nothing opened is named {wanted}")),
                            [one] => *one,
                            several => {
                                return Err(format!(
                                    "select: {wanted} names {} artifacts ({}); type more of the name or its number",
                                    several.len(),
                                    several
                                        .iter()
                                        .take(4)
                                        .map(|&i| format!("{:03} {}", i + 1, self.opened[i].name()))
                                        .collect::<Vec<_>>()
                                        .join(", ")
                                ))
                            }
                        }
                    }
                };
                // A filter that hides the artifact would hide the selection.
                if !self.visible_runs().contains(&index) {
                    self.runs_filter.clear();
                }
                let kept = self.kept();
                let moved = index != self.selected;
                self.selected = index;
                let notes = self.after_selection(Some(kept), moved);
                let entry = &self.opened[index];
                Ok(with_notes(
                    format!(
                        "selected {:03} {} ({}, {}); nothing was run",
                        index + 1,
                        entry.name(),
                        entry.kind_word(),
                        entry.status_word()
                    ),
                    &notes,
                ))
            }
            "refresh" => {
                // The selection is an artifact, not a row number: it is found again by its path
                // and name, and what the views showed of it is put back where it still exists.
                let selected = self.selected;
                let identity = self
                    .selected_entry()
                    .map(|e| (e.path().to_path_buf(), e.name()));
                let kept = self.kept();
                self.opened = open_paths(&self.paths);
                self.stamp_files(true);
                let found = identity.as_ref().and_then(|(path, name)| {
                    self.opened
                        .iter()
                        .position(|e| e.path() == path && &e.name() == name)
                });
                let mut notes = Vec::new();
                self.selected = match found {
                    Some(index) => index,
                    None => {
                        let fallback = selected.min(self.opened.len().saturating_sub(1));
                        if let Some((_, name)) = &identity {
                            notes.push(match self.opened.get(fallback) {
                                Some(entry) => {
                                    format!("{name} is no longer there: {} selected", entry.name())
                                }
                                None => format!("{name} is no longer there"),
                            });
                        }
                        fallback
                    }
                };
                notes.extend(self.after_selection(Some(kept), found.is_none()));
                for draft in self.drafts.values() {
                    if draft.changed_on_disk() {
                        notes.push(format!(
                            "{} changed on disk under its draft: `model reload` takes the file's, `model save PATH` keeps the draft",
                            draft.path.display()
                        ));
                        self.fell_back = true;
                    }
                }
                Ok(with_notes(
                    format!("re-read {} paths", self.paths.len()),
                    &notes,
                ))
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
                    "next" | "prev" | "previous" => {
                        let step: isize = if argument == "next" { 1 } else { -1 };
                        let ring = MainView::RING;
                        let start = ring.iter().position(|v| *v == self.view).unwrap_or(0);
                        let mut found = None;
                        for k in 1..=ring.len() {
                            let i = (start as isize + step * k as isize).rem_euclid(ring.len() as isize);
                            let candidate = ring[i as usize];
                            if self.view_available(candidate).is_ok() {
                                found = Some(candidate);
                                break;
                            }
                        }
                        found.ok_or_else(|| "plot next: no view to show".to_string())?
                    }
                    "observations" | "obs" => MainView::Observations,
                    "timeline" | "events" => MainView::Timeline,
                    "fit" | "trace" => MainView::FitTrace,
                    "monitor" => MainView::Monitor,
                    "simulation" | "sim" | "simulated" => MainView::Simulation,
                    "residuals" | "residual" | "res" => MainView::Residuals,
                    "shrinkage" | "eta" => MainView::Shrinkage,
                    other => {
                        return Err(format!(
                            "plot: `{other}` is not observations, timeline, fit, simulation, residuals, shrinkage, next or prev"
                        ))
                    }
                };
                self.view_available(view)?;
                // The record under the cursor stays the record under the cursor where the
                // new view has it.
                let record = self.current_record();
                self.view = view;
                self.focus = Focus::Plot;
                self.seek_record(&record);
                Ok(format!("plot: {}", view.word()))
            }
            "window" => {
                let words: Vec<&str> = argument.split_whitespace().collect();
                match words.as_slice() {
                    [] | ["all"] | ["none"] => {
                        self.x_window = None;
                        self.plot_cursor = 0;
                        Ok("window: the whole range".into())
                    }
                    [from, to] => {
                        let parse = |text: &str| {
                            text.parse::<f64>()
                                .ok()
                                .filter(|v| v.is_finite())
                                .ok_or_else(|| format!("window: `{text}` is not a number"))
                        };
                        let (from, to) = (parse(from)?, parse(to)?);
                        if from >= to {
                            return Err(format!(
                                "window: FROM must be below TO ({} … {})",
                                views::fmt_num(from),
                                views::fmt_num(to)
                            ));
                        }
                        self.x_window = Some((from, to));
                        self.plot_cursor = 0;
                        Ok(self.window_status())
                    }
                    _ => Err("window: FROM TO, or all".into()),
                }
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
            "endpoint" => {
                let endpoints = self.endpoints();
                if endpoints.len() < 2 {
                    return Err("endpoint: the selected artifact's model declares one endpoint, or none is opened".into());
                }
                let current = self.endpoint_filter();
                let count = endpoints.len();
                // `next` and `prev` step through every endpoint and then all of them.
                let chosen = match argument {
                    "" | "next" => match current {
                        None => Some(0),
                        Some(k) if k + 1 < count => Some(k + 1),
                        Some(_) => None,
                    },
                    "prev" | "previous" => match current {
                        None => Some(count - 1),
                        Some(0) => None,
                        Some(k) => Some(k - 1),
                    },
                    "all" | "none" => None,
                    id => match endpoints.iter().position(|(n, _)| n == id) {
                        Some(k) => Some(k),
                        None => {
                            return Err(format!(
                                "endpoint: `{id}` is not one of the model's endpoints ({})",
                                endpoints
                                    .iter()
                                    .map(|(n, _)| n.as_str())
                                    .collect::<Vec<_>>()
                                    .join(", ")
                            ))
                        }
                    },
                };
                self.endpoint = chosen.map(|k| endpoints[k].0.clone());
                self.events_cursor = 0;
                self.plot_cursor = 0;
                Ok(match chosen {
                    Some(k) => match &endpoints[k].1 {
                        Some(unit) => format!("endpoint {} ({unit})", endpoints[k].0),
                        None => format!("endpoint {} (no declared unit)", endpoints[k].0),
                    },
                    None if self.endpoints_share_a_unit() => "every endpoint".into(),
                    None => format!(
                        "every endpoint in the records and residuals; the observation plot shows {}, as their units differ",
                        endpoints[0].0
                    ),
                })
            }
            "curves" => {
                match argument {
                    "trace" | "traces" => {
                        if self
                            .selected_entry()
                            .is_none_or(|e| e.output_traces().is_empty())
                        {
                            return Err("curves: the selected run holds no output trace (`mantra fit --output-trace-request` writes them)".into());
                        }
                        self.trace_curves = true;
                    }
                    "record" | "records" => self.trace_curves = false,
                    "" => self.trace_curves = !self.trace_curves,
                    other => return Err(format!("curves: `{other}` is not record or trace")),
                }
                self.view = MainView::Observations;
                self.plot_cursor = 0;
                Ok(if self.trace_curves {
                    "curves: the run's output traces, each named by its context".into()
                } else {
                    "curves: the predictions at the records".into()
                })
            }
            "labels" => {
                self.labels = !self.labels;
                Ok(if self.labels {
                    "display labels on: ids are shown as their symbols".into()
                } else {
                    "display labels off: ids are shown exactly".into()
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
                let kept = self.kept();
                self.selected = before.min(self.opened.len().saturating_sub(1));
                let notes = self.after_selection(Some(kept), true);
                Ok(with_notes(
                    format!(
                        "jobs: {} ({} entries)",
                        root.display(),
                        self.opened.len() - before
                    ),
                    &notes,
                ))
            }
            "cancel" if self.selected_remote_job().is_some() => {
                let dir = self.selected_remote_job().expect("checked");
                let (_, said) = self.run_mantra(&["job", "cancel", &dir.display().to_string()])?;
                self.reread_selected_job();
                Ok(format!("cancel: {}", said.replace('\n', "; ")))
            }
            "result" => {
                let Some((dir, files)) = self.selected_entry().and_then(|e| e.job()) else {
                    return Err("result: the selected artifact is not a job".into());
                };
                let state = jobs::job_state(files);
                let Some(request) = files.request.clone() else {
                    return Err("result: the job's request does not read".into());
                };
                let path = request.result.path();
                if !Path::new(&path).exists() {
                    let job = dir
                        .file_name()
                        .map(|n| n.to_string_lossy().into_owned())
                        .unwrap_or_default();
                    return Err(if state.is_terminal() {
                        format!(
                            "result: job {job} ended {} without writing {path}; its exit record and log say why (`open` the job)",
                            state.word()
                        )
                    } else {
                        format!(
                            "result: job {job} is still {}; its result will be at {path} when it ends, and the monitor shows when",
                            state.word()
                        )
                    });
                }
                let target = match &request.result {
                    jobs::JobResult::RunRecord { project, .. } => project.clone(),
                    _ => path.clone(),
                };
                self.run_command("open", &crate::command::escape_word(&target))
                    .map(|opened| format!("result: {opened} ({target})"))
            }
            "sync" => {
                let dir = self
                    .selected_remote_job()
                    .ok_or("sync: the selected artifact is not a job at another site")?;
                let (out, notes) = self.run_mantra(&["job", "sync", &dir.display().to_string()])?;
                self.reread_selected_job();
                let report: serde_json::Value = serde_json::from_str(&out)
                    .map_err(|e| format!("sync: the report did not read: {e}"))?;
                let observation = &report["observation"];
                Ok(format!(
                    "sync: {} records copied back; the site says `{}` ({}); the job is {}{}",
                    report["mirrored"].as_array().map_or(0, Vec::len),
                    observation["raw"].as_str().unwrap_or("-"),
                    observation["state"].as_str().unwrap_or("not asked"),
                    report["state"].as_str().unwrap_or("unknown"),
                    if notes.is_empty() {
                        String::new()
                    } else {
                        format!("; {}", notes.replace('\n', "; "))
                    }
                ))
            }
            "retrieve" => {
                let dir = self
                    .selected_remote_job()
                    .ok_or("retrieve: the selected artifact is not a job at another site")?;
                let (out, _) = self.run_mantra(&["job", "retrieve", &dir.display().to_string()])?;
                let report: serde_json::Value = serde_json::from_str(&out)
                    .map_err(|e| format!("retrieve: the report did not read: {e}"))?;
                let path = report["path"].as_str().unwrap_or_default().to_string();
                let opened = self.run_command("open", &crate::command::escape_word(&path))?;
                Ok(format!(
                    "retrieve: {} files verified into {path}; {opened}",
                    report["files"]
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
                self.after_selection(None, true);
                Ok(if was_job {
                    format!("detached from {name}; the job keeps running")
                } else {
                    format!("closed {name}")
                })
            }
            "model" => self.model_command(argument),
            "report" => self.report_command(argument),
            "plotset" => self.plotset_command(argument),
            "figure" => self.figure_command(argument),
            "export" => self.export_command(argument),
            "mark" => {
                if argument == "clear" {
                    self.marks.clear();
                    return Ok("marks cleared".into());
                }
                let Some((project, attempt)) = self
                    .selected_entry()
                    .and_then(|e| e.project_run())
                    .map(|(p, a)| (p.to_path_buf(), a.to_string()))
                else {
                    return Err("mark: the selected artifact is not a project run".into());
                };
                let key = (project, attempt.clone());
                if let Some(position) = self.marks.iter().position(|m| *m == key) {
                    self.marks.remove(position);
                    return Ok(format!("unmarked {attempt}"));
                }
                self.marks.push(key);
                let letter =
                    char::from_u32('A' as u32 + self.marks.len() as u32 - 1).unwrap_or('?');
                // A run that is not a fit can be named in a comparison and is never compared:
                // said at the mark, not found later as a missing series.
                let not_a_fit = if self.selected_entry().is_some_and(|e| e.fit().is_none()) {
                    "; it is not a fit, so a comparison lists it indeterminate"
                } else {
                    ""
                };
                Ok(if self.marks.len() == 1 {
                    format!("marked {attempt} as A, the reference{not_a_fit}")
                } else {
                    format!("marked {attempt} as {letter}, a candidate{not_a_fit}")
                })
            }
            "compare" => {
                let mut words = argument.split_whitespace();
                match words.next() {
                    // `compare` is the comparison of the marks. While they stand it is the
                    // one already built, at the candidate and cursor it was left on.
                    None | Some("marked") => {
                        let stands = self
                            .comparison
                            .as_ref()
                            .is_some_and(|state| state.built_from == self.marks);
                        if stands && !matches!(self.view, MainView::Compare(_)) {
                            self.return_to_comparison()
                        } else {
                            self.build_comparison()
                        }
                    }
                    // The reference against the selected run, as the one candidate.
                    Some("with") => {
                        let Some(key) = self
                            .selected_entry()
                            .and_then(|e| e.project_run())
                            .map(|(p, a)| (p.to_path_buf(), a.to_string()))
                        else {
                            return Err(
                                "compare with: the selected artifact is not a project run".into()
                            );
                        };
                        let Some(reference) = self.marks.first().cloned() else {
                            return Err(
                                "compare with: mark the reference first (m on it), then select the candidate"
                                    .into(),
                            );
                        };
                        if reference == key {
                            return Err(format!(
                                "compare with: {} is the reference A; select the candidate",
                                key.1
                            ));
                        }
                        self.marks = vec![reference, key];
                        self.build_comparison()
                    }
                    Some("show") => {
                        let Some(state) = &mut self.comparison else {
                            return Err("compare: no comparison is shown; `compare` first".into());
                        };
                        let letter = words
                            .next()
                            .and_then(|w| w.chars().next())
                            .ok_or("compare show: name a candidate by its letter (B, C, ...)")?
                            .to_ascii_uppercase();
                        let attempt = state
                            .attempt_of(letter)
                            .ok_or_else(|| format!("compare show: no run is marked {letter}"))?
                            .to_string();
                        let Some(position) = state
                            .comparison
                            .results
                            .iter()
                            .skip(1)
                            .position(|r| r.attempt_id == attempt)
                        else {
                            return Err(format!(
                                "compare show: {attempt} is {}",
                                state.role_of(&attempt)
                            ));
                        };
                        state.candidate = position + 1;
                        let pair = state.pair();
                        if !matches!(self.view, MainView::Compare(_)) {
                            self.view = MainView::Compare(CompareView::Estimates);
                        }
                        self.plot_cursor = 0;
                        self.events_cursor = 0;
                        Ok(pair)
                    }
                    // One of the pair's runs on its own; the comparison stands and `compare`
                    // (C) returns to it where it was.
                    Some("open") => {
                        let Some(state) = &self.comparison else {
                            return Err("compare: no comparison is shown; `compare` first".into());
                        };
                        let letter = match words.next().and_then(|w| w.chars().next()) {
                            Some(letter) => letter.to_ascii_uppercase(),
                            None => state.candidate_letter(),
                        };
                        let attempt = state
                            .attempt_of(letter)
                            .ok_or_else(|| format!("compare open: no run is marked {letter}"))?
                            .to_string();
                        let project_dir = state.project.clone();
                        let index = self
                            .opened
                            .iter()
                            .position(|e| {
                                e.project_run()
                                    .is_some_and(|(p, a)| p == project_dir && a == attempt)
                            })
                            .ok_or_else(|| {
                                format!("compare open: {attempt} is not opened in the run list")
                            })?;
                        let left = match self.view {
                            MainView::Compare(view) => {
                                Some((view, self.plot_cursor, self.events_cursor))
                            }
                            _ => None,
                        };
                        if let (Some(state), Some(left)) = (&mut self.comparison, left) {
                            state.left_at = Some(left);
                        }
                        self.selected = index;
                        self.view = MainView::Observations;
                        self.after_selection(None, true);
                        self.focus = Focus::Runs;
                        Ok(format!(
                            "opened {letter} {attempt}; the comparison stands: C (`compare`) returns to it"
                        ))
                    }
                    Some("revise") => {
                        let letter = words.next().and_then(|w| w.chars().next());
                        let argument = match letter {
                            Some(letter) => format!("open {letter}"),
                            None => "open".to_string(),
                        };
                        let opened = self.run_command("compare", &argument)?;
                        let revised = self.model_command("revise")?;
                        Ok(format!("{opened}; {revised}"))
                    }
                    Some("clear") => {
                        let origin = self.comparison.take().map(|state| state.origin);
                        self.marks.clear();
                        if matches!(self.view, MainView::Compare(_)) {
                            self.view = MainView::Observations;
                        }
                        // Back to the run, view and panel the comparison was started from.
                        let Some((selected, view, focus)) = origin else {
                            return Ok("marks cleared".into());
                        };
                        if selected < self.opened.len() {
                            self.selected = selected;
                        }
                        self.after_selection(None, true);
                        if self.view_available(view).is_ok() {
                            self.view = view;
                        }
                        self.focus = focus;
                        Ok(format!(
                            "comparison and marks cleared; back to {}",
                            self.selected_entry().map(|e| e.name()).unwrap_or_default()
                        ))
                    }
                    Some(word @ ("estimates" | "spectrum" | "subjects")) => {
                        if self.comparison.is_none() {
                            return Err("compare: no comparison is shown; `compare` first".into());
                        }
                        self.view = MainView::Compare(match word {
                            "estimates" => CompareView::Estimates,
                            "spectrum" => CompareView::Spectrum,
                            _ => CompareView::Subjects,
                        });
                        self.focus = Focus::Plot;
                        self.plot_cursor = 0;
                        self.events_cursor = 0;
                        Ok(format!("compare: {word}"))
                    }
                    Some(word @ ("next" | "prev" | "previous")) => {
                        let Some(state) = &mut self.comparison else {
                            return Err("compare: no comparison is shown; `compare` first".into());
                        };
                        let candidates = state.comparison.results.len().saturating_sub(1);
                        if candidates == 0 {
                            return Err("compare: no compared candidate".into());
                        }
                        let current = state.candidate.max(1) - 1;
                        let next = if word == "next" {
                            (current + 1) % candidates
                        } else {
                            (current + candidates - 1) % candidates
                        };
                        state.candidate = next + 1;
                        let id = state.comparison.results[next + 1].attempt_id.clone();
                        let letter = state.candidate_letter();
                        if !matches!(self.view, MainView::Compare(_)) {
                            self.view = MainView::Compare(CompareView::Estimates);
                        }
                        self.plot_cursor = 0;
                        self.events_cursor = 0;
                        Ok(format!(
                            "candidate {letter}: {id} ({} of {candidates} compared)",
                            next + 1
                        ))
                    }
                    Some("save") => {
                        let name = words.next().map(str::to_string);
                        let Some(state) = &mut self.comparison else {
                            return Err("compare save: no comparison is shown".into());
                        };
                        let store = Store::open(&state.project)
                            .map_err(|e| format!("compare save: {e}"))?;
                        let write = store
                            .record_comparison(&state.comparison)
                            .map_err(|e| format!("compare save: {e}"))?;
                        let id = state.comparison.comparison_id.clone();
                        if let Some(name) = &name {
                            store
                                .set_ref(
                                    name,
                                    RefTarget {
                                        kind: RefKind::Comparison,
                                        id: id.clone(),
                                    },
                                )
                                .map_err(|e| format!("compare save: {e}"))?;
                        }
                        state.recorded = Some(id.clone());
                        Ok(format!(
                            "recorded {id}{}{} in {}",
                            match write {
                                project::ManifestWrite::Written => "",
                                project::ManifestWrite::Identical => " (already recorded)",
                            },
                            name.map(|n| format!(" as `{n}`")).unwrap_or_default(),
                            state.project.join("manifests/comparisons").display()
                        ))
                    }
                    Some(other) => Err(format!(
                        "compare: `{other}` is not with, estimates, spectrum, subjects, next, prev, show, open, save or clear"
                    )),
                }
            }
            "decide" => {
                let (choice, rationale) = argument
                    .split_once(char::is_whitespace)
                    .map(|(c, r)| (c, r.trim()))
                    .unwrap_or((argument, ""));
                if choice.is_empty() {
                    return Err(
                        "decide: A, B, an attempt id or indeterminate, then the rationale".into(),
                    );
                }
                if rationale.is_empty() {
                    return Err("decide: a rationale is needed after the choice".into());
                }
                let Some(state) = &mut self.comparison else {
                    return Err("decide: no comparison is shown; `compare` first".into());
                };
                // A single letter is a mark: A the reference, B, C, ... the candidates in
                // the order they were named; the store refuses one that was not compared.
                let letter = match choice.chars().collect::<Vec<_>>()[..] {
                    [letter] if letter.is_ascii_alphabetic() => Some(letter),
                    _ => None,
                };
                let outcome = match (choice, letter) {
                    ("indeterminate" | "none", _) => Outcome::Indeterminate,
                    (_, Some(letter)) => Outcome::Selected {
                        attempt_id: state
                            .attempt_of(letter)
                            .ok_or_else(|| {
                                format!("decide: no run is marked {}", letter.to_ascii_uppercase())
                            })?
                            .to_string(),
                    },
                    (id, None) => Outcome::Selected {
                        attempt_id: id.to_string(),
                    },
                };
                let store = Store::open(&state.project).map_err(|e| format!("decide: {e}"))?;
                // A decision rests on a recorded comparison: record it first where it is not.
                let recorded_now = state.recorded.is_none();
                if state.recorded.is_none() {
                    store
                        .record_comparison(&state.comparison)
                        .map_err(|e| format!("decide: {e}"))?;
                    state.recorded = Some(state.comparison.comparison_id.clone());
                }
                let recorder = self.fixed_recorder.clone().unwrap_or_else(|| Recorder {
                    agent: Agent {
                        frontend: "mantra-ui".into(),
                        user: std::env::var("USER").ok().filter(|u| !u.is_empty()),
                    },
                    recorded_at: mantra_api::bundle::format_utc_rfc3339(
                        std::time::SystemTime::now(),
                    ),
                });
                let decision = project::decide(
                    &store,
                    DecisionInput {
                        comparison: state.comparison.comparison_id.clone(),
                        exclusions: Vec::new(),
                        criteria: Vec::new(),
                        outcome,
                        rationale: rationale.to_string(),
                        supersedes: None,
                    },
                    &recorder,
                )
                .map_err(|e| format!("decide: {e}"))?;
                store
                    .record_decision(&decision)
                    .map_err(|e| format!("decide: {e}"))?;
                state.decided = Some(decision.decision_id.clone());
                state.decided_detail = Some((
                    match &decision.outcome {
                        Outcome::Selected { attempt_id } => format!(
                            "{} {attempt_id} selected",
                            state
                                .letter_of(attempt_id)
                                .map(String::from)
                                .unwrap_or_default()
                        ),
                        Outcome::Indeterminate => "indeterminate".into(),
                    },
                    decision.rationale.clone(),
                ));
                Ok(format!(
                    "decision recorded in the project ({}): {}, because: {}; decision {}, over comparison {}{}",
                    state.project.join("manifests/decisions").display(),
                    match &decision.outcome {
                        Outcome::Selected { attempt_id } => format!(
                            "selected {} {attempt_id}",
                            state.letter_of(attempt_id).map(String::from).unwrap_or_default()
                        ),
                        Outcome::Indeterminate => "indeterminate".into(),
                    },
                    decision.rationale,
                    views::short_hash(&decision.decision_id),
                    views::short_hash(&decision.comparison),
                    if recorded_now { " (the comparison was recorded with it)" } else { "" }
                ))
            }
            "search" => {
                self.runs_filter = argument.to_string();
                let mut notes = Vec::new();
                if let Some(&first) = self.visible_runs().first() {
                    if !self.visible_runs().contains(&self.selected) {
                        let kept = self.kept();
                        self.selected = first;
                        notes = self.after_selection(Some(kept), true);
                    }
                }
                self.focus = Focus::Runs;
                Ok(with_notes(
                    format!("{} runs match", self.visible_runs().len()),
                    &notes,
                ))
            }
            other => Err(format!("`{other}` is not a command; `help` lists them")),
        }
    }

    /// `bind SOURCE PROFILE [DEFINITIONS]` previews a binding in memory; `bind save EVENTS
    /// [REPORT]` writes what the preview shows, through the CLI's own `bind-data`.
    fn bind_command(&mut self, argument: &str) -> Result<String, String> {
        let words = crate::command::split_arguments(argument).map_err(|e| format!("bind: {e}"))?;
        if words.first().map(String::as_str) == Some("save") {
            let Some(binding) = self.selected_entry().and_then(|e| e.binding()) else {
                return Err("bind save: the selected artifact is not a data binding".into());
            };
            if !binding.bound() {
                return Err(
                    "bind save: the binding failed, so there are no events to write".into(),
                );
            }
            let Some(events) = words.get(1).map(|w| expand_home(w)) else {
                return Err("bind save: the events file to write is needed".into());
            };
            let report = words.get(2).map(|w| expand_home(w));
            if let Some(extra) = words.get(3) {
                return Err(format!("bind save: {extra} is one path too many"));
            }
            for path in std::iter::once(&events).chain(report.iter()) {
                if path.exists() {
                    return Err(format!(
                        "bind save: {} exists and is not overwritten; name a path where nothing is",
                        path.display()
                    ));
                }
            }
            let mut argv = vec![
                "bind-data".to_string(),
                binding.source_path.display().to_string(),
                "--binding".into(),
                binding.profile_path.display().to_string(),
                "--output".into(),
                events.display().to_string(),
            ];
            if let Some(report) = &report {
                argv.extend(["--report-output".into(), report.display().to_string()]);
            }
            if let Some(definitions) = &binding.definitions_path {
                argv.extend([
                    "--unit-definitions".into(),
                    definitions.display().to_string(),
                ]);
            }
            let records = binding.report.canonical_record_count;
            crate::draft::run_cli(&argv).map_err(|e| format!("bind save: {e}"))?;
            return Ok(format!(
                "bind save: wrote {records} canonical records to {}{}",
                events.display(),
                match &report {
                    Some(report) => format!(" and the binding report to {}", report.display()),
                    None => String::new(),
                }
            ));
        }
        let paths: Vec<PathBuf> = words.iter().map(|w| expand_home(w)).collect();
        let (Some(source), Some(profile)) = (paths.first(), paths.get(1)) else {
            return Err(
                "bind: a source CSV and its binding profile are needed (bind SOURCE.csv PROFILE)"
                    .into(),
            );
        };
        if let Some(missing) = paths.iter().find(|p| !p.exists()) {
            return Err(format!("bind: {} does not exist", missing.display()));
        }
        if !source
            .extension()
            .is_some_and(|e| e.eq_ignore_ascii_case("csv"))
        {
            return Err(format!(
                "bind: {} is not a .csv source; the source comes first, then its profile",
                source.display()
            ));
        }
        if !crate::open::is_schema(profile, "mantra.data-binding/") {
            return Err(format!(
                "bind: {} is not a mantra.data-binding profile",
                profile.display()
            ));
        }
        match paths.get(2) {
            Some(definitions)
                if !crate::open::is_schema(definitions, "mantra.unit-definitions/") =>
            {
                return Err(format!(
                    "bind: {} is not a mantra.unit-definitions document",
                    definitions.display()
                ));
            }
            _ => {}
        }
        if let Some(extra) = paths.get(3) {
            return Err(format!("bind: {} is one path too many", extra.display()));
        }
        let before = self.opened.len();
        let kept = self.kept();
        self.opened.extend(open_paths(&paths));
        self.paths.extend(paths);
        self.stamp_files(false);
        self.selected = before.min(self.opened.len().saturating_sub(1));
        let notes = self.after_selection(Some(kept), true);
        let status = match self.selected_entry().and_then(|e| e.binding()) {
            Some(b) if b.bound() => format!(
                "bind: {} source rows became {} canonical records ({}); a preview, `bind save EVENTS` writes it",
                b.report.source_record_count,
                b.report.canonical_record_count,
                b.report
                    .state_counts
                    .iter()
                    .map(|(state, count)| format!("{count} {state}"))
                    .collect::<Vec<_>>()
                    .join(", "),
            ),
            Some(b) => {
                return Err(format!(
                    "bind: refused, no events: {}",
                    b.report
                        .diagnostics
                        .first()
                        .map(|d| d.message.as_str())
                        .unwrap_or("unknown binding failure")
                ))
            }
            None => return Err("bind: the source did not open".into()),
        };
        Ok(with_notes(status, &notes))
    }

    /// `accept N` runs proposal N through the one dispatch, journaled as the agent's; `reject
    /// N|all` sets proposals aside. A proposal runs once.
    fn review_command(&mut self, id: &str, argument: &str) -> Result<String, String> {
        let Some(exchange) = &self.exchange else {
            return Err(format!("{id}: the agent has not answered yet"));
        };
        let count = exchange.proposals.len();
        let pending =
            |p: &crate::agent::Proposal| p.status == crate::agent::ProposalStatus::Pending;
        if id == "reject" && argument.trim() == "all" {
            let exchange = self.exchange.as_mut().expect("checked");
            let mut rejected = 0;
            for proposal in exchange.proposals.iter_mut().filter(|p| pending(p)) {
                proposal.status = crate::agent::ProposalStatus::Rejected;
                rejected += 1;
            }
            return Ok(format!("rejected {rejected} proposals; none ran"));
        }
        let index = argument
            .trim()
            .parse::<usize>()
            .ok()
            .filter(|n| (1..=count).contains(n))
            .ok_or_else(|| format!("{id}: a proposal's number, 1 to {count}"))?
            - 1;
        let proposal = exchange.proposals[index].clone();
        if !pending(&proposal) {
            return Err(format!(
                "{id}: proposal {} is not pending ({})",
                index + 1,
                serde_json::to_value(&proposal.status)
                    .ok()
                    .and_then(|v| v["status"].as_str().map(str::to_string))
                    .unwrap_or_default()
            ));
        }
        if id == "reject" {
            self.exchange.as_mut().expect("checked").proposals[index].status =
                crate::agent::ProposalStatus::Rejected;
            return Ok(format!(
                "rejected proposal {}: `{} {}`",
                index + 1,
                proposal.command,
                proposal.argument
            ));
        }
        let ok = self.dispatch(&proposal.command, &proposal.argument, "agent");
        let message = self.status.clone();
        if let Some(exchange) = self.exchange.as_mut() {
            exchange.proposals[index].status = crate::agent::ProposalStatus::Accepted {
                ok,
                message: message.clone(),
            };
        }
        // The command's own outcome is the status line; it is said to be the agent's.
        let line = format!(
            "accepted proposal {} (`{} {}`): {message}",
            index + 1,
            proposal.command,
            proposal.argument
        );
        if ok {
            Ok(line)
        } else {
            Err(line)
        }
    }

    /// The selected job's directory, where it runs at another site.
    pub fn selected_remote_job(&self) -> Option<PathBuf> {
        let (dir, files) = self.selected_entry()?.job()?;
        files.remote.as_ref().map(|_| dir.to_path_buf())
    }

    fn reread_selected_job(&mut self) {
        if let Some(progress) = self
            .opened
            .get_mut(self.selected)
            .and_then(|e| e.progress_mut())
        {
            progress.poll();
            progress.reread_job();
        }
    }

    /// Runs `mantra ARGS` (the executable a submission runs): what it printed on stdout and
    /// its warnings, or its refusal.
    fn run_mantra(&self, args: &[&str]) -> Result<(String, String), String> {
        let mantra = self.mantra.clone()?;
        let output = std::process::Command::new(&mantra)
            .args(args)
            .stdin(std::process::Stdio::null())
            .output()
            .map_err(|e| format!("{} did not start: {e}", mantra.display()))?;
        let stderr = String::from_utf8_lossy(&output.stderr)
            .lines()
            .map(|l| {
                l.trim_start_matches("warning: ")
                    .trim_start_matches("Error: ")
            })
            .collect::<Vec<_>>()
            .join("\n");
        if output.status.success() {
            Ok((String::from_utf8_lossy(&output.stdout).into_owned(), stderr))
        } else {
            Err(format!(
                "{}: {}",
                args[..2].join(" "),
                stderr.replace('\n', "; ")
            ))
        }
    }

    /// The model and events files the selected artifact names, for a request.
    fn request_inputs(&self) -> Result<(Vec<PathBuf>, String), String> {
        let entry = self
            .selected_entry()
            .ok_or_else(|| "nothing is opened: open a model and its events first".to_string())?;
        let absolute = |p: &Path| std::path::absolute(p).unwrap_or_else(|_| p.to_path_buf());
        match entry {
            Opened::ModelEvents(m) => Ok((
                vec![absolute(&m.model_path), absolute(&m.events_path)],
                entry.name(),
            )),
            Opened::Bundle(b) if b.origin == crate::open::BundleOrigin::Directory => Ok((
                vec![
                    absolute(&b.path.join(&b.manifest.model.path)),
                    absolute(&b.path.join(&b.manifest.events.path)),
                ],
                entry.name(),
            )),
            Opened::Bundle(_) => Err(
                "a project run's analysis is submitted to its project: `fit revision` (from the run) records it as a project attempt".into(),
            ),
            Opened::Binding(_) => Err(
                "a job reads files: `bind save EVENTS` writes the bound events, then open the model with them".into(),
            ),
            // A job of an analysis names its model and events in its request.
            Opened::Progress(p) => {
                let argv = p
                    .job
                    .as_ref()
                    .and_then(|(_, files)| files.request.as_ref())
                    .map(|request| request.argv.clone())
                    .unwrap_or_default();
                match argv.get(1..4) {
                    Some([command, model, events])
                        if crate::request::ANALYSES.contains(&command.as_str()) =>
                    {
                        Ok((vec![PathBuf::from(model), PathBuf::from(events)], entry.name()))
                    }
                    _ => Err(format!(
                        "the selected {} names no model and events of an analysis",
                        entry.kind_word()
                    )),
                }
            }
            Opened::Model(_) => Err(
                "a model on its own has no events: open it with its events (open MODEL EVENTS)".into(),
            ),
            other => Err(format!(
                "the selected artifact ({}) is not a model with its events",
                other.kind_word()
            )),
        }
    }

    fn show_request(&mut self, said: &str) -> Result<String, String> {
        let Some(request) = &self.request else {
            return Err("request: none is being prepared".into());
        };
        self.view = MainView::Request;
        self.model_scroll = (0, 0);
        self.focus = Focus::Plot;
        Ok(match &request.preview {
            Ok(p) if p.status == mantra_api::jobs::PreviewStatus::Ready => {
                format!("{said}; the request is ready: `submit` submits it")
            }
            Ok(p) => format!(
                "{said}; the request would be refused: {}",
                p.refusals.first().cloned().unwrap_or_default()
            ),
            Err(error) => format!("{said}; the preview failed: {error}"),
        })
    }

    /// `fit [--FLAG VALUE...]` (or another analysis): a request over the selected model and
    /// events, previewed by the CLI's own dry run.
    fn request_command(&mut self, command: &str, argument: &str) -> Result<String, String> {
        let mut words =
            crate::command::split_arguments(argument).map_err(|e| format!("{command}: {e}"))?;
        let mut request = if words.first().map(String::as_str) == Some("revision") {
            // `fit revision [REVISION VIEW]`: an attempt in the project.
            words.remove(0);
            let explicit: Vec<String> = words
                .iter()
                .take_while(|w| !w.starts_with("--"))
                .cloned()
                .collect();
            words.drain(..explicit.len());
            let selected = self.selected_revision();
            let (project, revision, view) = match explicit.as_slice() {
                [revision, view] => {
                    let project = selected
                        .as_ref()
                        .map(|(p, _, _)| p.clone())
                        .or_else(|| self.committed.as_ref().map(|(p, _, _)| p.clone()))
                        .or_else(|| self.project.clone())
                        .ok_or_else(|| format!("{command} revision: no project is open"))?;
                    (project, revision.clone(), view.clone())
                }
                [] => match (&self.committed, &selected) {
                    // The revision just committed, on the view of the run it came from.
                    (Some((project, revision, view)), _) if !view.is_empty() => {
                        (project.clone(), revision.clone(), view.clone())
                    }
                    (_, Some((project, revision, view))) => {
                        (project.clone(), revision.clone(), view.clone())
                    }
                    _ => {
                        return Err(format!(
                            "{command} revision: select a project run, `model commit` a revision, or name REVISION VIEW"
                        ))
                    }
                },
                _ => {
                    return Err(format!(
                        "{command} revision: REVISION and VIEW together, or neither"
                    ))
                }
            };
            crate::request::Request::for_project(command, &project, &revision, &view)
                .map_err(|e| format!("{command} revision: {e}"))?
        } else {
            let (inputs, source) = self
                .request_inputs()
                .map_err(|e| format!("{command}: {e}"))?;
            let jobs_root = jobs::jobs_root(
                self.jobs_root.as_deref(),
                self.project.as_deref(),
                &jobs::root::process_env,
            )
            .path;
            crate::request::Request::new(command, inputs, jobs_root, source)
                .map_err(|e| format!("{command}: {e}"))?
        };
        // `--a 1 2 --b`: each flag with the words after it.
        let mut current: Option<(String, Vec<String>)> = None;
        for word in words {
            if word.starts_with("--") {
                if let Some((flag, values)) = current.take() {
                    request
                        .set(&flag, values)
                        .map_err(|e| format!("{command}: {e}"))?;
                }
                current = Some((word, Vec::new()));
            } else {
                match &mut current {
                    Some((_, values)) => values.push(word),
                    None => {
                        return Err(format!(
                            "{command}: {word} is not an option; the model and events are the selected artifact's"
                        ))
                    }
                }
            }
        }
        if let Some((flag, values)) = current {
            request
                .set(&flag, values)
                .map_err(|e| format!("{command}: {e}"))?;
        }
        request.refresh();
        self.request = Some(request);
        self.show_request(&format!("{command}: previewed"))
    }

    /// `submit [again]`: once per request as it stands, after a preview that is ready.
    fn submit_command(&mut self, argument: &str) -> Result<String, String> {
        let words =
            crate::command::split_arguments(argument).map_err(|e| format!("submit: {e}"))?;
        let mut again = false;
        let mut profile = None;
        let mut rest = words.iter();
        while let Some(word) = rest.next() {
            match word.as_str() {
                "again" => again = true,
                "--profile" => {
                    profile = Some(expand_home(
                        rest.next()
                            .ok_or("submit --profile: the execution profile's path is needed")?,
                    ))
                }
                other => {
                    return Err(format!(
                        "submit: `{other}` is neither `again` nor --profile PATH"
                    ))
                }
            }
        }
        if let Some(profile) = &profile {
            let request = self
                .request
                .as_mut()
                .expect("available only with a request");
            if request.target != crate::request::Target::OneOff {
                return Err("submit --profile: a project attempt is recorded by the project on this machine; run the analysis at the site as a one-off job".into());
            }
            if !profile.is_file() {
                return Err(format!(
                    "submit --profile: {} does not exist",
                    profile.display()
                ));
            }
            request.profile = Some(profile.clone());
        }
        let draft_edits = {
            let request = self
                .request
                .as_ref()
                .expect("available only with a request");
            request
                .inputs
                .first()
                .and_then(|model| {
                    self.drafts.iter().find(|(path, draft)| {
                        !draft.steps.is_empty()
                            && std::path::absolute(path).ok().as_deref() == Some(model.as_path())
                    })
                })
                .map(|(_, draft)| draft.steps.len())
        };
        if let Some(edits) = draft_edits {
            return Err(format!(
                "submit: the model has {edits} unsaved draft edit(s); the job would read the file as saved. `model save` first, or `model revert`"
            ));
        }
        let request = self
            .request
            .as_mut()
            .expect("available only with a request");
        let argv = request.argv();
        if let Some(earlier) = request.submitted_as_is(&argv) {
            if !again {
                return Err(format!(
                    "submit: this request was submitted as {}; `submit again` makes a new attempt",
                    earlier.job_id
                ));
            }
        }
        let mut said = Vec::new();
        if again
            && request.submitted_as_is(&argv).is_some()
            && request.target == crate::request::Target::OneOff
        {
            said.push(
                request
                    .next_destination()
                    .map_err(|e| format!("submit again: {e}"))?,
            );
            request.refresh();
        }
        match &request.preview {
            Ok(p) if p.status == mantra_api::jobs::PreviewStatus::Ready => {}
            Ok(p) => {
                return Err(format!(
                    "submit: refused, nothing was submitted: {}",
                    p.refusals.first().cloned().unwrap_or_default()
                ))
            }
            Err(error) => {
                return Err(format!(
                    "submit: no preview, nothing was submitted: {error}"
                ))
            }
        }
        let mantra = self
            .mantra
            .clone()
            .map_err(|e| format!("submit: nothing was submitted: {e}"))?;
        let request = self
            .request
            .as_mut()
            .expect("available only with a request");
        let argv = request.argv();
        let (submitted, note) = request
            .submit(&mantra, argv)
            .map_err(|e| format!("submit: {e}"))?;
        if let Some(note) = note {
            said.push(note);
        }
        // The job opens on its monitor.
        let kept = self.kept();
        let before = self.opened.len();
        let directory = submitted.directory.clone();
        self.opened
            .extend(open_paths(std::slice::from_ref(&directory)));
        self.paths.push(directory);
        self.selected = before.min(self.opened.len().saturating_sub(1));
        let notes = self.after_selection(Some(kept), true);
        self.view = MainView::Monitor;
        said.insert(
            0,
            format!(
                "submitted {}; its monitor is open (a job outlives the workspace; `request` returns to the request)",
                submitted.job_id
            ),
        );
        Ok(with_notes(said.join("; "), &notes))
    }

    /// Tab after `open `: completes the path being typed from the filesystem, to what every
    /// match shares, and says how many there are. False where the palette is not on an `open`
    /// argument, so Tab keeps its other meanings.
    fn complete_open_path(&mut self) -> bool {
        // A highlighted path row is what Tab fills.
        if self.palette.selected_kind() == Some(crate::command::SuggestionKind::Path)
            && self.palette.completable()
        {
            self.palette.complete();
            self.refresh_palette();
            self.palette.selected = 0;
            self.set_status(
                "the path was filled in; Enter runs the command, Tab or the arrows go on",
                StateKind::Neutral,
            );
            return true;
        }
        let input = self.palette.input.clone();
        let Some((start, word)) = self.path_argument() else {
            return false;
        };
        let command = self.palette.parsed().0;
        let partial = expand_home(&word).to_string_lossy().into_owned();
        let Some(completion) = crate::command::complete_path(&partial) else {
            self.set_status(
                format!("{command}: {partial} is not in a directory that reads"),
                StateKind::Fail,
            );
            return true;
        };
        let shown = |names: &[String]| {
            let mut text = names.iter().take(6).cloned().collect::<Vec<_>>().join(", ");
            if names.len() > 6 {
                text.push_str(", ...");
            }
            text
        };
        match completion.matches.len() {
            0 => self.set_status(
                format!("{command}: nothing starts with {partial}"),
                StateKind::Fail,
            ),
            1 => self.set_status(
                format!("{command}: {}", completion.completed),
                StateKind::Neutral,
            ),
            n => self.set_status(
                format!(
                    "{command}: {n} match: {}; the arrows pick one from the list",
                    shown(&completion.matches)
                ),
                StateKind::Neutral,
            ),
        }
        if !completion.matches.is_empty() {
            let text = format!(
                "{}{}",
                &input[..start],
                crate::command::escape_word(&completion.completed)
            );
            self.palette.set(&text);
            self.refresh_palette();
        }
        true
    }

    /// Enter in the palette: a highlighted command that is not the typed word fills the input
    /// first, and waits where it takes an argument that is not typed yet, or where nothing was
    /// typed at all (a bare Enter never runs a command the user has not seen in the input); then
    /// what the input says runs.
    fn run_palette(&mut self) {
        if let Some(question) = self.palette.input.trim_start().strip_prefix('@') {
            let question = question.trim().to_string();
            self.palette.remember();
            if self.dispatch("ask", &question, "palette") {
                self.palette.clear();
            }
            self.refresh_palette();
            return;
        }
        let (word, _) = self.palette.parsed();
        let nothing_typed = word.is_empty();
        if self.palette.completable() || (nothing_typed && !self.palette.suggestions.is_empty()) {
            let kind = self.palette.selected_kind();
            let Some(spec) = self.palette.complete() else {
                return;
            };
            self.refresh_palette();
            if kind == Some(crate::command::SuggestionKind::Alias) {
                self.palette.selected = 0;
                self.set_status(
                    format!(
                        "that is `{}` here: filled in; complete it and Enter",
                        self.palette.input.trim()
                    ),
                    StateKind::Neutral,
                );
                return;
            }
            if kind == Some(crate::command::SuggestionKind::Path) {
                // A path picked from the list is filled, never run: the command is the user's.
                self.palette.selected = 0;
                self.set_status(
                    format!("{}: the path was filled in; Enter runs it", spec.id),
                    StateKind::Neutral,
                );
                return;
            }
            let (_, argument) = self.palette.parsed();
            match spec.argument {
                Some(what) if argument.is_empty() => {
                    self.set_status(
                        if spec.requires_argument {
                            format!("{}: type its {what}, then Enter", spec.id)
                        } else {
                            format!("{}: type its {what}, or Enter for the default", spec.id)
                        },
                        StateKind::Neutral,
                    );
                    return;
                }
                None if nothing_typed => {
                    self.set_status(format!("{}: Enter runs it", spec.id), StateKind::Neutral);
                    return;
                }
                _ => {}
            }
        }
        let Some((id, argument)) = self.palette.resolve() else {
            if !word.is_empty() {
                self.set_status(
                    format!("no command `{word}`: `help` (or `?` with nothing typed) lists them"),
                    StateKind::Fail,
                );
            }
            return;
        };
        if crate::command::spec(&id).is_none() {
            self.set_status(
                format!("no command `{id}`: `help` (or `?` with nothing typed) lists them"),
                StateKind::Fail,
            );
            return;
        }
        self.palette.remember();
        if self.dispatch(&id, &argument, "palette") {
            self.palette.clear();
            self.palette_list = false;
            // What was typed came from the palette, and the next thing typed goes there too:
            // a command moves focus only where moving focus is what it is for.
            if !matches!(
                id.as_str(),
                "runs" | "events" | "details" | "search" | "help" | "quit"
            ) {
                self.focus = Focus::Palette;
            }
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
            let kept = self.kept();
            self.selected = visible[next];
            let notes = self.after_selection(Some(kept), true);
            // The status is this move's: what could not come along, or nothing.
            if notes.is_empty() {
                self.set_status(String::new(), StateKind::Neutral);
            } else {
                self.set_status(notes.join("; "), StateKind::Warn);
            }
        }
    }

    fn move_events(&mut self, delta: isize) {
        let count = if self.strip_is_comparison() {
            views::compare::rows(self).2.len()
        } else if self.strip_is_records() {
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
        // The plot cursor follows the row's record where the plot has it.
        if let Some(row) = self.strip_source_rows().get(self.events_cursor).copied() {
            if let Some(spec) = self.plot_spec() {
                if let Some(cursor) =
                    views::plot::cursor_for_row(&spec, self.window_for(&spec), row)
                {
                    self.plot_cursor = cursor;
                }
            }
        }
    }

    /// The source row of each strip row.
    fn strip_source_rows(&self) -> Vec<u64> {
        if self.strip_is_comparison() {
            Vec::new()
        } else if self.strip_is_records() {
            views::records::rows(self)
                .2
                .into_iter()
                .map(|r| r.source_row as u64)
                .collect()
        } else {
            self.filtered_records()
                .iter()
                .map(|r| r.source_row as u64)
                .collect()
        }
    }

    fn move_cursor(&mut self, delta: isize) {
        let Some(spec) = self.plot_spec() else {
            return;
        };
        let window = self.window_for(&spec);
        let count = views::plot::cursor_count(&spec, window);
        if count == 0 {
            return;
        }
        self.plot_cursor =
            (self.plot_cursor as isize + delta).clamp(0, count as isize - 1) as usize;
        self.dirty = true;
        // On a comparison plot the row is the point's index on the other axis.
        if let MainView::Compare(view) = self.view {
            if let Some(point) = views::plot::cursor_point(&spec, window, self.plot_cursor) {
                // The estimates put each run on its own sub-row: the row is the rounded y.
                let row = match view {
                    CompareView::Estimates => point.y.round(),
                    CompareView::Spectrum | CompareView::Subjects => point.x,
                };
                if row.is_finite() && row >= 0.0 {
                    self.events_cursor = row as usize;
                }
            }
            return;
        }
        // The strip's row follows the point's record.
        if let Some(row) =
            views::plot::cursor_point(&spec, window, self.plot_cursor).and_then(|p| p.source_row)
        {
            if let Some(index) = self.strip_source_rows().iter().position(|r| *r == row) {
                self.events_cursor = index;
            }
        }
    }

    fn window_status(&self) -> String {
        match self.x_window {
            None => "window: the whole range".to_string(),
            Some((lo, hi)) => {
                let unit = self
                    .plot_spec()
                    .and_then(|s| s.x.unit)
                    .map(|u| format!(" {u}"))
                    .unwrap_or_default();
                format!(
                    "window {} {} {}{unit} (display only: the analysis data are unchanged)",
                    views::fmt_num(lo),
                    self.theme.glyph("…", ".."),
                    views::fmt_num(hi)
                )
            }
        }
    }

    /// Zooms the time window by `factor` (above one narrows it) about the cursor's point, or
    /// pans it by `shift` of its width; the window stays inside the data and is dropped when
    /// it covers it.
    fn move_window(&mut self, factor: f64, shift: f64) {
        let Some((data_lo, data_hi)) = self.time_range() else {
            self.set_status("the window applies to a plot against time", StateKind::Fail);
            return;
        };
        let (lo, hi) = self.x_window.unwrap_or((data_lo, data_hi));
        let width = hi - lo;
        let centre = if factor != 1.0 {
            self.cursor_point().map(|p| p.x).unwrap_or((lo + hi) / 2.0)
        } else {
            (lo + hi) / 2.0
        } + shift * width;
        let new_width = (width / factor).min(data_hi - data_lo);
        let mut new_lo = centre - new_width / 2.0;
        let mut new_hi = centre + new_width / 2.0;
        if new_lo < data_lo {
            new_hi += data_lo - new_lo;
            new_lo = data_lo;
        }
        if new_hi > data_hi {
            new_lo -= new_hi - data_hi;
            new_hi = data_hi;
        }
        let new_lo = new_lo.max(data_lo);
        self.x_window = if new_lo <= data_lo && new_hi >= data_hi {
            None
        } else {
            Some((new_lo, new_hi))
        };
        self.plot_cursor = 0;
        let status = self.window_status();
        self.set_status(status, StateKind::Ok);
    }

    /// Esc in a panel: back to every subject while one is selected, else to the palette.
    fn escape(&mut self) {
        if self.subject.is_some() {
            self.dispatch("subject", "all", "key");
        } else {
            self.focus = Focus::Palette;
        }
    }

    /// A view's availability on the selected artifact, by name.
    pub fn view_available(&self, view: MainView) -> Result<(), String> {
        let entry = self.selected_entry();
        match view {
            MainView::Timeline if entry.and_then(|e| e.events()).is_none() => {
                Err("plot timeline: the selected artifact has no events".into())
            }
            MainView::FitTrace if entry.and_then(|e| e.fit()).is_none() => {
                Err("plot fit: the selected artifact has no fit".into())
            }
            MainView::Monitor if entry.and_then(|e| e.progress()).is_none() => {
                Err("monitor: the selected artifact has no progress stream".into())
            }
            MainView::Simulation if entry.and_then(|e| e.simulation()).is_none() => {
                Err("plot simulation: the selected artifact has no simulation report".into())
            }
            MainView::Residuals | MainView::Shrinkage
                if entry.and_then(|e| e.diagnostics()).is_none() =>
            {
                Err(format!(
                    "plot {}: the selected artifact has no diagnostics",
                    view.word()
                ))
            }
            // `kinds` and `templates` print with nothing selected.
            MainView::Model(ModelView::Output) => Ok(()),
            MainView::Model(_) if entry.and_then(|e| e.model()).is_none() => Err(match entry {
                Some(e) => format!(
                    "model: the selected artifact ({}) carries no model package",
                    e.kind_word()
                ),
                None => "model: nothing is opened; `model new PATH` starts a model".into(),
            }),
            MainView::Request if self.request.is_none() => Err(
                "request: none is being prepared; `fit` on a model and its events starts one"
                    .into(),
            ),
            MainView::Compare(_) if self.comparison.is_none() => {
                Err("compare: mark two project runs (m) and run `compare` (C)".into())
            }
            MainView::Figure
                if self
                    .figures
                    .as_ref()
                    .and_then(|f| f.figure.as_ref())
                    .is_none() =>
            {
                Err(
                    "figure: open a project figure (`figure ID`) or a plotset (`plotset NAME`)"
                        .into(),
                )
            }
            MainView::Observations
                if entry.is_none_or(|e| {
                    e.events().is_none()
                        && e.fit()
                            .and_then(|f| f.population_evaluation.as_ref())
                            .is_none()
                        && e.diagnostics().is_none()
                }) =>
            {
                Err("plot observations: the selected artifact has no observations".into())
            }
            _ => Ok(()),
        }
    }

    fn page(&self) -> isize {
        (self.size.1 as isize / 3).max(5)
    }

    /// Reads the live feeds; true when something moved.
    pub fn tick(&mut self) -> bool {
        let mut changed = false;
        let mut unrecorded = Vec::new();
        for entry in &mut self.opened {
            if let Some(progress) = entry.progress_mut() {
                let undecided = progress.registration.is_none();
                changed |= progress.poll();
                if let (true, Some(Err(reason))) = (undecided, &progress.registration) {
                    unrecorded.push(reason.clone());
                }
            }
        }
        // A project job that ended without its attempt recorded is said so on the read that
        // found it, never left to look complete (issue #358).
        if let Some(reason) = unrecorded.first() {
            self.set_status(
                format!("job ended but its attempt was not recorded: {reason}"),
                StateKind::Fail,
            );
        }
        if let Some(waiting) = self.agent_waiting.as_mut() {
            if let Some(answer) = waiting.poll() {
                self.agent_waiting = None;
                changed = true;
                match answer {
                    Ok(exchange) => {
                        let (pending, refused) = exchange.proposals.iter().fold(
                            (0, 0),
                            |(p, r), proposal| match proposal.status {
                                crate::agent::ProposalStatus::Refused { .. } => (p, r + 1),
                                _ => (p + 1, r),
                            },
                        );
                        self.set_status(
                            format!(
                                "{} answered: {pending} proposals to review (`accept N`, `reject N|all`){}",
                                exchange.agent,
                                if refused > 0 { format!("; {refused} refused, not workspace commands") } else { String::new() }
                            ),
                            StateKind::Ok,
                        );
                        if let Some(previous) = self.exchange.replace(exchange) {
                            self.agent_history.push(previous);
                        }
                        self.view = MainView::Agent;
                    }
                    Err(error) => self.set_status(format!("ask: {error}"), StateKind::Fail),
                }
            }
        }
        self.disk_ticks += 1;
        if self.disk_ticks >= DISK_CHECK_TICKS {
            self.disk_ticks = 0;
            changed |= self.check_disk();
        }
        if changed {
            self.dirty = true;
        }
        // A held record that left the feed's window cannot be held any more.
        if let Some(held) = self.monitor_hold {
            if !self.monitor_sequences().contains(&held) {
                self.monitor_hold = None;
                self.set_status(
                    format!("record {held} left the feed's window: following the tail"),
                    StateKind::Warn,
                );
            }
        }
        changed
    }

    /// A script's `wait-agent`: ticks until the agent being asked has answered, failed or been
    /// stopped, or `limit` (default the agent's own time limit) has passed, which is said on the
    /// status line and leaves the agent running. With no agent being asked it says so.
    pub fn wait_for_agent(&mut self, limit: Option<std::time::Duration>) {
        if self.agent_waiting.is_none() {
            self.set_status(
                "wait-agent: no agent is being asked".to_string(),
                StateKind::Warn,
            );
            return;
        }
        let limit = limit.unwrap_or(crate::agent::AGENT_TIME_LIMIT);
        let start = std::time::Instant::now();
        while self.agent_waiting.is_some() {
            self.tick();
            if self.agent_waiting.is_none() {
                break;
            }
            if start.elapsed() >= limit {
                self.set_status(
                    format!(
                        "wait-agent: the agent had not answered within {} s; it is still being asked (Esc stops it)",
                        limit.as_secs()
                    ),
                    StateKind::Warn,
                );
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(20));
        }
    }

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
                Action::Up | Action::Char('k') => {
                    self.help_scroll = self.help_scroll.saturating_sub(1)
                }
                Action::Down | Action::Char('j') => {
                    self.help_scroll = self.help_scroll.saturating_add(1)
                }
                Action::PageUp => self.help_scroll = self.help_scroll.saturating_sub(page),
                Action::PageDown => self.help_scroll = self.help_scroll.saturating_add(page),
                Action::Home => self.help_scroll = 0,
                Action::End => self.help_scroll = u16::MAX / 2,
                _ => {}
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

    /// The diagnostic record's overlay: it scrolls, copies, toggles its full form and closes.
    fn handle_report(&mut self, action: Action) {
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
    }

    fn handle_palette(&mut self, action: Action) {
        match action {
            // `?` with nothing typed is the footer's help, not a character to type.
            Action::Char('?') if self.palette.input.trim().is_empty() => {
                self.help = true;
                self.help_scroll = 0;
            }
            Action::Enter | Action::Up | Action::Down
                if self.palette.input.trim().is_empty() && !self.palette_list =>
            {
                self.palette_list = true;
                self.set_status(
                    "every command: type to narrow the list, ↑↓ to choose, Enter to run",
                    StateKind::Neutral,
                );
            }
            Action::Char(d)
                if d.is_ascii_digit()
                    && self.palette_list
                    && self.palette.parsed().0.is_empty()
                    && !self.palette.suggestions.is_empty() =>
            {
                // A row number with nothing typed picks that suggestion; a digit after a
                // command word is its argument.
                let index = (d as usize - '0' as usize).saturating_sub(1);
                let shown = self.palette.suggestions.len().min(SUGGESTION_ROWS);
                if index < shown {
                    self.palette.selected = index;
                    if let Some(spec) = self.palette.complete() {
                        self.refresh_palette();
                        self.set_status(
                            match spec.argument {
                                Some(what) => format!("{}: type its {what}", spec.id),
                                None => format!("{}: Enter runs it", spec.id),
                            },
                            StateKind::Neutral,
                        );
                    }
                } else {
                    self.set_status(
                        format!("no suggestion {d}; 1 to {shown} pick one"),
                        StateKind::Fail,
                    );
                }
            }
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
                    self.palette_list = false;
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
                self.focus = Focus::Palette;
                self.palette.set("search ");
                self.refresh_palette();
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

    fn handle_runs(&mut self, action: Action) {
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
    fn monitor_sequences(&self) -> Vec<u64> {
        self.selected_entry()
            .and_then(|e| e.progress())
            .map(|p| p.tail.iterations.iter().map(|e| e.sequence).collect())
            .unwrap_or_default()
    }

    /// Moves the monitor's record strip. Leaving the last record stops following the tail and
    /// holds the record reached, by its sequence number, so records that arrive do not move
    /// it; reaching the last record again follows.
    fn monitor_move(&mut self, delta: isize) {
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

    fn handle_events(&mut self, action: Action) {
        if matches!(
            self.view,
            MainView::Model(_) | MainView::Request | MainView::Agent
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
                if let Some(id) = self.strip_subjects().get(self.events_cursor).cloned() {
                    self.dispatch("subject", &id, "key");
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
    fn handle_model(&mut self, action: Action) {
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
            Action::Escape => self.escape(),
            Action::Char(c) => {
                self.shortcut(c);
            }
            _ => {}
        }
    }

    fn handle_plot(&mut self, action: Action) {
        if matches!(
            self.view,
            MainView::Model(_) | MainView::Request | MainView::Agent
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
            Action::Escape => self.escape(),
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
        let suggestion_rows = if self.palette_list_shown() {
            self.palette.suggestions.len().min(SUGGESTION_ROWS) as u16
        } else {
            0
        };
        let frame_layout = layout::frame(
            area,
            1 + suggestion_rows,
            self.status_lines(area.width as usize).len() as u16,
        );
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
        if let Some((text, full, scroll)) = &self.report {
            let title = format!(
                " diagnostic record{} {} y copy {} f {} {} Esc closes ",
                if *full { " (full)" } else { "" },
                self.theme.glyph("·", "-"),
                self.theme.glyph("·", "-"),
                if *full { "redacted form" } else { "full form" },
                self.theme.glyph("·", "-"),
            );
            let lines: Vec<Line> = text.lines().map(|l| Line::from(l.to_string())).collect();
            self.render_overlay(frame, frame_layout.body, &title, lines, *scroll);
        }
        self.dirty = false;
    }

    fn render_main(&self, frame: &mut Frame, area: Rect) {
        if self.view == MainView::Monitor {
            views::monitor::render(frame, area, self);
            return;
        }
        if let MainView::Model(view) = self.view {
            views::model::render(frame, area, self, view);
            return;
        }
        if self.view == MainView::Request {
            views::request::render(frame, area, self);
            return;
        }
        if self.view == MainView::Agent {
            views::agent::render(frame, area, self);
            return;
        }
        let (plot_area, strip) = layout::main_split(area);
        match self.plot_spec() {
            Some(spec) => views::plot::render(
                frame,
                plot_area,
                &spec,
                views::plot::PlotOptions {
                    // A spec that declares a log axis is drawn on one; `l` toggles it off.
                    log_y: self.log_y != (spec.y.scale == AxisScale::Log10),
                    cursor: self.plot_cursor_for(&spec),
                    normalize_per_series: self.view == MainView::FitTrace,
                    focused: self.focus == Focus::Plot,
                    x_window: self.window_for(&spec),
                },
                &self.theme,
            ),
            None => {
                let block = views::panel("plot", None, self.focus == Focus::Plot, &self.theme);
                let lines: Vec<Line> = match self.selected_entry() {
                    // A binding that failed has no events, and says why where they would be.
                    Some(Opened::Binding(b)) if !b.bound() => {
                        let mut lines = vec![Line::from(Span::styled(
                            "the binding was refused: no events were bound, and none partly",
                            self.theme.state(StateKind::Fail),
                        ))];
                        lines.extend(b.report.diagnostics.iter().map(|d| {
                            Line::from(Span::styled(d.message.clone(), self.theme.dim()))
                        }));
                        lines
                    }
                    Some(_) => vec![Line::from(Span::styled(
                        "nothing to plot in the selected artifact",
                        self.theme.dim(),
                    ))],
                    // An empty workspace says what works from here.
                    None => [
                        "nothing opened",
                        "",
                        "open PATH          a bundle, a fit, simulation or diagnostics output, a job",
                        "open MODEL EVENTS  a model package and its events document",
                        "open DIR           a project, a jobs root or a directory of bundles",
                        "bind CSV PROFILE   preview a source CSV bound by its declared profile",
                        "jobs               the jobs root",
                        "",
                        "Tab after `open ` completes a path; a path with spaces takes quotes",
                    ]
                    .iter()
                    .map(|text| Line::from(Span::styled(*text, self.theme.dim())))
                    .collect(),
                };
                frame.render_widget(Paragraph::new(lines).block(block), plot_area);
            }
        }
        if self.strip_is_comparison() {
            views::compare::render(frame, strip, self);
        } else if self.strip_is_records() {
            views::records::render(frame, strip, self);
        } else {
            views::events::render(frame, strip, self);
        }
    }

    fn render_header(&self, frame: &mut Frame, area: Rect) {
        let theme = &self.theme;
        // What is selected, what it is, whether it is valid, whose records, which view.
        let dot = theme.glyph("·", "-");
        let pair = self
            .comparison
            .as_ref()
            .filter(|_| self.strip_is_comparison())
            .map(|state| state.pair());
        let context = match self.selected_entry() {
            // A comparison is about its pair, whichever run the list has selected.
            Some(_) if pair.is_some() => format!(
                "comparison {dot} {} {dot} {}",
                pair.unwrap_or_default(),
                self.view.word()
            ),
            Some(entry) => {
                let mut subject = match &self.subject {
                    Some(subject) => format!(" {dot} subject {subject}"),
                    None => String::new(),
                };
                // A model of several endpoints says which one the workspace follows (#423).
                if self.endpoints().len() > 1 {
                    subject.push_str(&match (&self.endpoint, self.endpoint_filter()) {
                        (Some(id), Some(_)) => format!(" {dot} endpoint {id}"),
                        _ => format!(" {dot} every endpoint"),
                    });
                }
                let changed = if self.entry_changed_on_disk(self.selected) {
                    format!(" {dot} changed on disk (r re-reads)")
                } else {
                    String::new()
                };
                format!(
                    "{} {dot} {} {dot} {}{changed}{subject} {dot} {}",
                    entry.name(),
                    entry.kind_word(),
                    entry.status_word(),
                    self.view.word()
                )
            }
            None => "no artifact".to_string(),
        };
        let right = format!("v{} ", self.version);
        // A long identity (a comparison's pair) is cut before it reaches the version.
        let context = clip(
            &context,
            (area.width as usize).saturating_sub(14 + right.chars().count()),
        );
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
            let back = match (self.subject.is_some(), theme.glyphs) {
                (true, true) => " · Esc all subjects",
                (true, false) => " - Esc all subjects",
                (false, _) => "",
            };
            let hint = match (self.focus, theme.glyphs) {
                (Focus::Plot | Focus::Events, true) if self.view == MainView::Request => {
                    "↑↓ ←→ scroll · set --FLAG VALUE · unset --FLAG · submit"
                }
                (Focus::Plot | Focus::Events, false) if self.view == MainView::Request => {
                    "up/down left/right scroll - set --FLAG VALUE - unset --FLAG - submit"
                }
                (Focus::Plot | Focus::Events, true) if matches!(self.view, MainView::Model(_)) => {
                    "↑↓ ←→ scroll · Home top · M listing/map · v view"
                }
                (Focus::Plot | Focus::Events, false) if matches!(self.view, MainView::Model(_)) => {
                    "up/down left/right scroll - Home top - M listing/map - v view"
                }
                (Focus::Runs, true) => {
                    "↑↓ select · Enter details · / search · v view · n/p subject · q quit"
                }
                (Focus::Runs, false) => {
                    "up/down select - Enter details - / search - v view - n/p subject - q quit"
                }
                (Focus::Events, true) => "↑↓ records · Enter select subject · n/p subject",
                (Focus::Events, false) => "up/down records - Enter select subject - n/p subject",
                (Focus::Plot, true) => {
                    "←→ cursor · +/- zoom · </> pan · 0 reset · v view · o/t/f/s/e views · l log"
                }
                (Focus::Plot, false) => {
                    "left/right cursor - +/- zoom - </> pan - 0 reset - v view - o/t/f/s/e views - l log"
                }
                (Focus::Details, true) => "↑↓ scroll",
                (Focus::Details, false) => "up/down scroll",
                (Focus::Palette, _) => "",
            };
            let used: usize = 2 + self.palette.input.chars().count();
            let hint = clip(
                &format!("{hint}{back}"),
                (input_area.width as usize).saturating_sub(used + 1),
            );
            let pad = (input_area.width as usize).saturating_sub(used + hint.chars().count() + 1);
            spans.push(Span::raw(" ".repeat(pad)));
            spans.push(Span::styled(hint, theme.dim()));
        } else if self.palette.input.is_empty() && !self.palette_list_shown() {
            // An empty palette says what it is for and where single-key commands go.
            spans.push(Span::styled(
                clip(
                    &format!(
                        "type a command: fit, open, compare, model, decide, help {} Enter lists every one {} Tab to the panels, where keys like m, C and n act",
                        theme.glyph("·", "-"),
                        theme.glyph("·", "-")
                    ),
                    (input_area.width as usize).saturating_sub(3),
                ),
                theme.dim(),
            ));
        } else if let Some(ghost) = self.palette_ghost() {
            // The highlighted command's remainder, dimmed after the cursor: what Enter or Tab
            // fills in.
            spans.push(Span::styled(ghost, theme.dim()));
        }
        frame.render_widget(Paragraph::new(Line::from(spans)), input_area);
        if focused {
            let cursor_x =
                input_area.x + 2 + self.palette.input[..self.palette.cursor].chars().count() as u16;
            frame.set_cursor_position(Position::new(
                cursor_x.min(input_area.right().saturating_sub(1)),
                input_area.y,
            ));
        }
        if focused && self.palette_list_shown() {
            // The window follows the highlighted row, so one below the sixth is still seen.
            let first = (self.palette.selected + 1).saturating_sub(suggestion_rows as usize);
            let lines: Vec<Line> = self
                .palette
                .suggestions
                .iter()
                .enumerate()
                .skip(first)
                .take(suggestion_rows as usize)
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
                        Availability::Available if s.detail.is_some() => {
                            spans.push(Span::raw(views::clip(
                                s.detail.as_deref().unwrap_or_default(),
                                (input_area.width as usize).saturating_sub(16),
                            )));
                        }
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

    /// The status in lines of the terminal's width, when it does not fit beside the shortest
    /// key hint: a status is never cut, and three lines hold the longest the workspace says.
    /// Empty when it fits on the footer's one line.
    fn status_lines(&self, width: usize) -> Vec<String> {
        const ROOM_FOR_KEYS: usize = 24;
        let count = self.status.chars().count();
        if count + ROOM_FOR_KEYS + 3 <= width || width < 20 {
            return vec![String::new()];
        }
        let mut lines = views::wrap_at_separators(&format!(" {}", self.status), width);
        if lines.len() > 3 {
            lines.truncate(3);
            if let Some(last) = lines.last_mut() {
                *last = clip(last, width.saturating_sub(18));
                last.push_str(" (`report` has it)");
            }
        }
        lines
    }

    fn render_footer(&self, frame: &mut Frame, area: Rect) {
        let theme = &self.theme;
        let wrapped = self.status_lines(area.width as usize);
        if wrapped.len() > 1 || !wrapped[0].is_empty() {
            let lines: Vec<Line> = wrapped
                .into_iter()
                .map(|l| Line::from(Span::styled(l, theme.state(self.status_kind))))
                .collect();
            frame.render_widget(Paragraph::new(lines), area);
            return;
        }
        let keys = if theme.glyphs {
            "q quit │ ? help │ Ctrl+P palette │ Tab panel │ ↑↓ Enter navigate │ v view │ Esc back"
        } else {
            "q quit | ? help | Ctrl+P palette | Tab panel | up/down Enter navigate | v view | Esc back"
        };
        let status = if self.status.is_empty() {
            String::new()
        } else {
            format!("{} ", self.status)
        };
        // The status has the room first: a long one shortens the key hints, never itself.
        let keys = clip(
            keys,
            (area.width as usize).saturating_sub(status.chars().count() + 2),
        );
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

    /// The help overlay's lines: one entry per line, grouped, never wrapped.
    pub fn help_lines(&self, width: usize) -> Vec<Line<'static>> {
        let theme = &self.theme;
        let g = |unicode: &'static str, ascii: &'static str| theme.glyph(unicode, ascii);
        let key = |k: String, text: &str| {
            Line::from(vec![
                Span::styled(format!("{k:<18}"), theme.accent()),
                Span::raw(clip(text, width.saturating_sub(18))),
            ])
        };
        let mut lines = vec![Line::from(Span::styled(
            format!("This panel: {}", self.focus.word()),
            theme.title(),
        ))];
        for (keys, text) in self.panel_keys() {
            lines.push(key(keys, &text));
        }
        lines.push(Line::from(""));
        lines.extend(vec![
            Line::from(Span::styled("Panels", theme.title())),
            key("Tab / Shift+Tab".into(), "next / previous panel; in the palette, Tab fills the highlighted command"),
            key("Ctrl+P or :".into(), "the palette"),
            key("Enter".into(), "palette: fill the highlighted command, then run it (one that takes an argument waits); runs: details; events: the row's subject"),
            key("1 … 9".into(), "palette, nothing typed: fill that row's command"),
            key(format!("{} {} j k", g("↑", "up"), g("↓", "down")), "move in a list, scroll the details or this help"),
            key("Esc".into(), "every subject while one is selected, else the palette (in the palette: clear, then leave)"),
            key("/".into(), "search the runs"),
            key("r".into(), "re-read every opened path"),
            key("q  Ctrl+C".into(), "quit; a running job is not touched"),
            Line::from(""),
            Line::from(Span::styled("Subject and views (any panel)", theme.title())),
            key("n / p".into(), "next / previous subject"),
            key("N / P".into(), "next / previous simulation replicate"),
            key("E".into(), "the next endpoint of the model, then every endpoint"),
            key("v / V".into(), "next / previous view the artifact supports"),
            key("o".into(), "observations, with the selected subject's individual and population predictions"),
            key("t".into(), "event timeline, one lane per record state"),
            key("f".into(), "the fit trace"),
            key("s".into(), "simulated observations"),
            key("e".into(), "residuals"),
            key("x / a".into(), "the next residual kind / the residual's axis (time or prediction)"),
            key("l".into(), "log y axis"),
            key("M".into(), "the model: its listing, then its map (row source -> column target); arrows scroll it"),
            Line::from(""),
            Line::from(Span::styled("Plot panel", theme.title())),
            key(format!("{} {} [ ] h", g("←", "left"), g("→", "right")), "cursor over the points; the point is highlighted and the strip follows it"),
            key("+ / -".into(), "zoom the time window in / out about the cursor"),
            key("< / >".into(), "pan the time window by a quarter"),
            key("0".into(), "the whole time range"),
            Line::from(""),
            Line::from(Span::styled("Jobs", theme.title())),
            key("c".into(), "request the selected job's cancellation"),
            key("d".into(), "detach: close the entry here; the job keeps running"),
            Line::from(""),
            Line::from(Span::styled("Comparison (project runs)", theme.title())),
            key("m".into(), "mark the selected run: the first mark is the reference A, the next B, ..."),
            key("C".into(), "compare the marked runs; then v cycles estimates, spectrum and subjects"),
            key("b / B".into(), "the next / previous compared candidate in the table and inspector (the plots show them all)"),
            key("compare with".into(), "compare the reference A with the selected run"),
            key("compare open B".into(), "one run of the pair on its own; C returns to the comparison where it was left"),
            key("report".into(), "a diagnostic record of this screen, to show someone what happened"),
            Line::from(""),
            Line::from(Span::styled("Commands", theme.title())),
        ]);
        for command in COMMANDS {
            let argument = command.argument.unwrap_or("");
            lines.push(Line::from(vec![
                Span::styled(format!("{:<10}", command.id), theme.accent()),
                Span::styled(format!("{argument:<28}"), theme.dim()),
                Span::raw(clip(command.description, width.saturating_sub(38))),
            ]));
        }
        lines
    }

    /// The keys that act in the focused panel, each with what it would act on now.
    pub fn panel_keys(&self) -> Vec<(String, String)> {
        let g = |unicode: &'static str, ascii: &'static str| self.theme.glyph(unicode, ascii);
        let arrows = format!("{} {}", g("↑", "up"), g("↓", "down"));
        let selected = self
            .selected_entry()
            .map(|e| e.name())
            .unwrap_or_else(|| "nothing".into());
        let subject = match &self.subject {
            Some(subject) => format!("subject {subject}"),
            None => "every subject".into(),
        };
        let mut keys: Vec<(String, String)> = match self.focus {
            Focus::Palette => vec![
                (
                    "Enter".into(),
                    match self.palette.resolve() {
                        Some((id, argument)) if argument.is_empty() => format!("runs `{id}`, or fills it first where another row is highlighted"),
                        Some((id, argument)) => format!("runs `{id} {argument}`"),
                        None => "fills the highlighted command; nothing runs until it is in the input".into(),
                    },
                ),
                ("Tab".into(), "fills the highlighted command; after `open `, completes the path".into()),
                (arrows.clone(), "the highlighted suggestion".into()),
                ("Esc".into(), "clears the input, then leaves the palette".into()),
            ],
            Focus::Runs => {
                let mut keys = vec![
                    (arrows.clone(), format!("select an artifact (selected: {selected}); the subject and view come along where it has them")),
                    ("Enter".into(), format!("the details of {selected}")),
                    ("d".into(), format!("close {selected} here")),
                ];
                if self.selected_entry().is_some_and(|e| e.project_run().is_some()) {
                    keys.push(("m".into(), format!("mark or unmark {selected} for a comparison")));
                }
                if self.selected_entry().is_some_and(|e| e.job().is_some()) {
                    keys.push(("c".into(), format!("request the cancellation of {selected}")));
                }
                keys
            }
            Focus::Plot => vec![
                (
                    format!("{} {}", g("←", "left"), g("→", "right")),
                    format!("the cursor over the points of {} ({subject})", self.view.word()),
                ),
                ("+ - < > 0".into(), match self.x_window {
                    Some(_) => format!("the time window ({})", self.window_status()),
                    None => "the time window (the whole range now)".into(),
                }),
                ("v / V".into(), format!("the next / previous view of {selected}")),
            ],
            Focus::Events if self.view == MainView::Monitor => vec![
                (arrows.clone(), "a progress record; leaving the last one holds the record reached while new ones are counted".into()),
                ("End".into(), "follow the tail again".into()),
            ],
            Focus::Events => vec![
                (arrows.clone(), "a row; the plot cursor follows its record".into()),
                ("Enter".into(), match self.strip_subjects().get(self.events_cursor) {
                    Some(id) if !id.is_empty() => format!("select subject {id}, the row's"),
                    _ => "select the row's subject".into(),
                }),
            ],
            Focus::Details => vec![(arrows.clone(), format!("scroll the details of {selected}"))],
        };
        if self.focus != Focus::Palette {
            keys.push((
                "n / p".into(),
                format!("the next / previous subject of {selected} (now: {subject})"),
            ));
            keys.push((
                "Esc".into(),
                if self.subject.is_some() {
                    "back to every subject".into()
                } else {
                    "to the palette".into()
                },
            ));
        }
        if let (Some(state), true) = (&self.comparison, self.focus != Focus::Palette) {
            keys.push((
                "b / B".into(),
                format!(
                    "the next / previous compared candidate (now: {} of {})",
                    state.candidate_letter(),
                    state.compared_candidates()
                ),
            ));
        }
        keys
    }

    fn render_help(&self, frame: &mut Frame, area: Rect) {
        let width = area.width.saturating_sub(2).clamp(1, 110);
        let lines = self.help_lines(width.saturating_sub(2) as usize);
        let visible = area.height.saturating_sub(4) as usize;
        let last = lines.len().saturating_sub(visible);
        let top = (self.help_scroll as usize).min(last);
        let place = format!(
            "lines {}–{} of {}",
            top + 1,
            (top + visible).min(lines.len()),
            lines.len()
        );
        let title = if self.theme.glyphs {
            format!(" help · {place} · ↑↓ PgUp PgDn Home End · Esc closes ")
        } else {
            format!(" help - {place} - up/down PgUp PgDn Home End - Esc closes ")
        };
        self.render_overlay(frame, area, &title, lines, top as u16);
    }

    /// A scrollable box over the body: the help and the diagnostic record.
    fn render_overlay(
        &self,
        frame: &mut Frame,
        area: Rect,
        title: &str,
        lines: Vec<Line>,
        scroll: u16,
    ) {
        let theme = &self.theme;
        // Never larger than the screen, however small the terminal is.
        let width = area.width.saturating_sub(2).clamp(1, 110).min(area.width);
        let height = area
            .height
            .saturating_sub(2)
            .min(lines.len() as u16 + 2)
            .max(3)
            .min(area.height);
        let popup = Rect::new(
            area.x + (area.width - width) / 2,
            area.y + (area.height - height) / 2,
            width,
            height,
        );
        frame.render_widget(Clear, popup);
        let visible = height.saturating_sub(2) as usize;
        let max_scroll = lines.len().saturating_sub(visible) as u16;
        let scroll = scroll.min(max_scroll);
        let block = Block::bordered()
            .title(title.to_string())
            .border_style(theme.accent());
        frame.render_widget(
            Paragraph::new(lines).block(block).scroll((scroll, 0)),
            popup,
        );
    }

    /// The highlighted command's remainder after what is typed, with its argument's name:
    /// shown dimmed after the palette's cursor.
    /// Whether the command list drops below the palette's input.
    pub fn palette_list_shown(&self) -> bool {
        self.focus == Focus::Palette
            && !self.help
            && (self.palette_list || !self.palette.input.trim().is_empty())
    }

    fn palette_ghost(&self) -> Option<String> {
        let (word, argument) = self.palette.parsed();
        let selected = self.palette.suggestions.get(self.palette.selected)?;
        let id = selected.spec.id;
        if selected.fill.is_some() {
            return None;
        }
        if word.is_empty() || !argument.is_empty() || !self.palette.input.ends_with(&word) {
            return None;
        }
        let remainder = if id.starts_with(&word) && id != word {
            id[word.len()..].to_string()
        } else if id != word {
            format!(" {} {id}", self.theme.glyph("→", "->"))
        } else {
            String::new()
        };
        let argument = selected
            .spec
            .argument
            .map(|a| format!(" {a}"))
            .unwrap_or_default();
        let ghost = format!("{remainder}{argument}");
        (!ghost.is_empty()).then_some(ghost)
    }
}

/// A path with a leading `~/` read from the user's home directory.
fn expand_home(text: &str) -> PathBuf {
    match (text.strip_prefix("~/"), std::env::var_os("HOME")) {
        (Some(rest), Some(home)) => PathBuf::from(home).join(rest),
        _ => PathBuf::from(text),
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
