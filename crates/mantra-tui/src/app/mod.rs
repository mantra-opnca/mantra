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
use ratatui::widgets::{Block, Clear, Paragraph};
use ratatui::Frame;
use std::collections::{BTreeSet, HashMap, VecDeque};
use std::path::{Path, PathBuf};

mod artifacts;
mod chrome;
mod comparing;
mod derive;
mod dispatch;
mod figures;
mod input;
mod job_commands;
mod modeling;
mod palette;
mod pointer;
mod requests;
mod searching;
mod selection;
mod viewing;

pub(crate) use pointer::{Hint, PlotGeometry, Regions, RowSpan};
pub use searching::{PanelSearch, SearchTarget};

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
    /// A stage's or a pipeline's result as a page, by its own law.
    Result,
    /// A diagnostics report through one more of `mantra plot`'s builders.
    Diagnostic(DiagnosticView),
    /// The figure of a document opened on its own: a figure file, or a predictive check's.
    Document,
}

/// The diagnostic figures beyond the residuals against an axis and the shrinkage: each the
/// builder of the `mantra plot` command named beside it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DiagnosticView {
    /// Observations against a prediction (`mantra plot gof`).
    GoodnessOfFit,
    /// A residual's histogram and its quantiles against the normal's (`plot residual-histogram`,
    /// `plot residual-qq`).
    ResidualHistogram,
    ResidualQq,
    /// The subject-level random effects' estimates: their distribution over the prior's
    /// density, and their quantiles (`mantra plot random-effects`).
    EffectDistribution,
    EffectQq,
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
    pub const RING: [MainView; 20] = [
        MainView::Result,
        MainView::Document,
        MainView::Observations,
        MainView::Timeline,
        MainView::FitTrace,
        MainView::Simulation,
        MainView::Residuals,
        MainView::Diagnostic(DiagnosticView::GoodnessOfFit),
        MainView::Diagnostic(DiagnosticView::ResidualHistogram),
        MainView::Diagnostic(DiagnosticView::ResidualQq),
        MainView::Shrinkage,
        MainView::Diagnostic(DiagnosticView::EffectDistribution),
        MainView::Diagnostic(DiagnosticView::EffectQq),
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
            MainView::Result => "result",
            MainView::Diagnostic(DiagnosticView::GoodnessOfFit) => "goodness of fit",
            MainView::Diagnostic(DiagnosticView::ResidualHistogram) => "residual histogram",
            MainView::Diagnostic(DiagnosticView::ResidualQq) => "residual QQ",
            MainView::Diagnostic(DiagnosticView::EffectDistribution) => "random effects",
            MainView::Diagnostic(DiagnosticView::EffectQq) => "random effects QQ",
            MainView::Document => "document figure",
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

/// The furthest each scrolling page can go: written by the frame that drew it (a view holds
/// the workspace by shared reference), read by the next key.
#[derive(Debug)]
pub(crate) struct ScrollMax {
    pub details: std::cell::Cell<u16>,
    pub help: std::cell::Cell<u16>,
    pub report: std::cell::Cell<u16>,
    pub page_rows: std::cell::Cell<u16>,
    pub page_columns: std::cell::Cell<u16>,
}

impl Default for ScrollMax {
    /// Before a frame measured anything, nothing is held back.
    fn default() -> Self {
        let open = || std::cell::Cell::new(u16::MAX);
        Self {
            details: open(),
            help: open(),
            report: open(),
            page_rows: open(),
            page_columns: open(),
        }
    }
}

/// One command the workspace ran, with where it came from and how it ended: what the status
/// line said, kept so a confusing sequence can be reported and replayed (`report`).
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize)]
pub struct JournalEntry {
    /// `palette` (typed), `key` (a shortcut or a contextual action), `mouse` (a click) or
    /// `agent` (an accepted proposal).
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
    /// The pipeline stage whose own result the inspector shows, by its id.
    pub stage: Option<String>,
    /// The simulation replicate shown, or every replicate.
    pub replicate: Option<usize>,
    /// The residual drawn and what it is drawn against.
    pub residual: ResidualKind,
    pub residual_axis: ResidualAxis,
    /// The prediction a goodness-of-fit view sets the observations against.
    pub gof: plot::diagnostics::PredictionKind,
    /// The panel of a figure of several the plot shows (`panel next|prev|N`), from 0.
    pub panel: usize,
    /// Which of a predictive check's figures is shown (`check NAME|next|prev`); `None` is the
    /// one its command draws by default.
    pub check_view: Option<usize>,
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
    /// Counts every change to what the views derive from (the opened artifacts, a comparison,
    /// a figure, a draft): what is derived is kept until it moves (`touch`).
    epoch: std::cell::Cell<u64>,
    plot_cache: std::cell::RefCell<Option<(String, Option<PlotSpec>)>>,
    pub(crate) page_cache: std::cell::RefCell<Option<(String, Result<String, String>)>>,
    pub status: String,
    pub status_kind: StateKind,
    pub dirty: bool,
    pub quit: bool,
    pub help: bool,
    pub help_scroll: u16,
    pub details_scroll: u16,
    /// The furthest each scroll offset can go, as the last frame measured it.
    pub(crate) scroll_max: ScrollMax,
    /// Where the last frame drew what a click or a search reads.
    pub(crate) regions: Regions,
    /// The search open in a panel (`/`).
    pub search: Option<PanelSearch>,
    /// Whether the workspace takes the mouse; off, the terminal's own selection works.
    pub mouse: bool,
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
            stage: None,
            replicate: None,
            residual: ResidualKind::Cwres,
            residual_axis: ResidualAxis::Time,
            gof: plot::diagnostics::PredictionKind::Ipred,
            panel: 0,
            check_view: None,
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
            epoch: std::cell::Cell::new(0),
            plot_cache: std::cell::RefCell::new(None),
            page_cache: std::cell::RefCell::new(None),
            status: String::new(),
            status_kind: StateKind::Neutral,
            dirty: true,
            quit: false,
            help: false,
            help_scroll: 0,
            details_scroll: 0,
            scroll_max: ScrollMax::default(),
            regions: Regions::default(),
            search: None,
            mouse: true,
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
    /// What the views derived is no longer what they would derive: called wherever an
    /// artifact, a comparison, a figure or a draft changed.
    pub(crate) fn touch(&self) {
        self.epoch.set(self.epoch.get().wrapping_add(1));
    }

    pub(crate) fn epoch(&self) -> u64 {
        self.epoch.get()
    }

    fn stamp_files(&mut self, again: bool) {
        self.touch();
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
            self.touch();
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
