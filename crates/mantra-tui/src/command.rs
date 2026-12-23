//! One command system: a typed registry the palette, the shortcuts and (later) an agent all
//! invoke. A command that cannot run now says why.

use nucleo_matcher::pattern::{CaseMatching, Normalization, Pattern};
use nucleo_matcher::{Config, Matcher};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CommandSpec {
    pub id: &'static str,
    pub title: &'static str,
    pub description: &'static str,
    /// What the argument is, where the command takes one.
    pub argument: Option<&'static str>,
    /// Whether the command does nothing without its argument (`open`); every other argument has
    /// a default (`plot` shows the default view, `subject` moves to the next one).
    pub requires_argument: bool,
}

pub const COMMANDS: &[CommandSpec] = &[
    CommandSpec {
        id: "open",
        title: "open",
        description:
            "open a bundle, a model and events pair, a fit output, a progress file or a jobs root",
        argument: Some("PATH [EVENTS]"),
        requires_argument: true,
    },
    CommandSpec {
        id: "refresh",
        title: "refresh",
        description: "re-read every opened path",
        argument: None,
        requires_argument: false,
    },
    CommandSpec {
        id: "bind",
        title: "bind",
        description: "preview a CSV bound by its profile; nothing is written until `bind save EVENTS`: records by state, units, the source row of every record",
        argument: Some("SOURCE.csv PROFILE [UNIT-DEFINITIONS], or: save EVENTS [REPORT]"),
        requires_argument: true,
    },
    CommandSpec {
        id: "select",
        title: "select",
        description: "select an opened artifact by its name, a part of it, or its number in the run list; it only selects",
        argument: Some("NAME|NUMBER"),
        requires_argument: true,
    },
    CommandSpec {
        id: "runs",
        title: "runs",
        description: "focus the run list",
        argument: None,
        requires_argument: false,
    },
    CommandSpec {
        id: "events",
        title: "events",
        description: "focus the event table",
        argument: None,
        requires_argument: false,
    },
    CommandSpec {
        id: "plot",
        title: "plot",
        description: "show a plot: observations, timeline, fit (the trace), simulation, residuals or shrinkage",
        argument: Some("observations|timeline|fit|simulation|residuals|shrinkage"),
        requires_argument: false,
    },
    CommandSpec {
        id: "plotset",
        title: "plotset",
        description: "show a project plotset's figures in turn (figure next/prev); `render` draws it first, recording the figures that changed",
        argument: Some("NAME [render]"),
        requires_argument: true,
    },
    CommandSpec {
        id: "figure",
        title: "figure",
        description: "show a project figure by ref, id or the short id its footer prints; next/prev steps through an opened plotset",
        argument: Some("ID|next|prev"),
        requires_argument: true,
    },
    CommandSpec {
        id: "export",
        title: "export",
        description: "write the shown figure (.svg, .png or .html): a project figure's recorded export, its bytes verified against the manifest; any other plot as `mantra plot render` draws its figure",
        argument: Some("PATH"),
        requires_argument: true,
    },
    CommandSpec {
        id: "details",
        title: "details",
        description: "focus the details pane",
        argument: None,
        requires_argument: false,
    },
    CommandSpec {
        id: "monitor",
        title: "monitor",
        description: "show the live monitor of the selected progress stream or job",
        argument: None,
        requires_argument: false,
    },
    CommandSpec {
        id: "subject",
        title: "subject",
        description: "select a subject by id, or the next or previous one",
        argument: Some("ID|next|prev|all"),
        requires_argument: false,
    },
    CommandSpec {
        id: "endpoint",
        title: "endpoint",
        description: "follow one endpoint of the model, by its declared id, or every endpoint (the observation plot never puts two units on one axis)",
        argument: Some("NAME|next|prev|all"),
        requires_argument: false,
    },
    CommandSpec {
        id: "mouse",
        title: "mouse",
        description: "turn the mouse on or off in the workspace; off, the terminal's own text selection works as it does anywhere",
        argument: Some("on|off"),
        requires_argument: false,
    },
    CommandSpec {
        id: "stage",
        title: "stage",
        description: "show one stage of a pipeline's result, by its id, under the pipeline's page",
        argument: Some("NAME|next|prev"),
        requires_argument: false,
    },
    CommandSpec {
        id: "panel",
        title: "panel",
        description: "show another panel of a figure that has several (an effect, a stratum, a metric): the terminal draws one at a time",
        argument: Some("next|prev|N"),
        requires_argument: false,
    },
    CommandSpec {
        id: "check",
        title: "check",
        description: "show another figure of a predictive check's summary, by its name (a view, a statistic, `percentiles`, `censored-fraction`)",
        argument: Some("NAME|next|prev"),
        requires_argument: false,
    },
    CommandSpec {
        id: "replicate",
        title: "replicate",
        description: "select a simulation replicate by number, or the next or previous one",
        argument: Some("N|next|prev|all"),
        requires_argument: false,
    },
    CommandSpec {
        id: "residual",
        title: "residual",
        description: "choose the residual drawn (cwres, npde, iwres, wres, res, ires, dev_res, geodesic) and its axis",
        argument: Some("KIND [time|prediction]"),
        requires_argument: false,
    },
    CommandSpec {
        id: "curves",
        title: "curves",
        description: "the observations view's prediction curves: the predictions at the records, or the run's output traces (individual and typical curves, each named by its context, split at every dose)",
        argument: Some("record|trace"),
        requires_argument: false,
    },
    CommandSpec {
        id: "log",
        title: "log",
        description: "toggle a log scale on the plot's y axis",
        argument: None,
        requires_argument: false,
    },
    CommandSpec {
        id: "labels",
        title: "labels",
        description: "toggle display labels: ids written as their symbols (omega_variance[ETA_CL] as ω²(CL)), on plots and parameter tables",
        argument: None,
        requires_argument: false,
    },
    CommandSpec {
        id: "window",
        title: "window",
        description: "show only this time window on the plot, or the whole range",
        argument: Some("FROM TO|all"),
        requires_argument: false,
    },
    CommandSpec {
        id: "model",
        title: "model",
        description: "the selected model: its listing or map; or edit it as a draft with any `mantra model` leaf (set-parameter CL --value 5 sets CL's value, its initial estimate), then draft, undo (the last edit), revert, check, status (what the draft lacks), review (what it means), save [PATH], reload; new PATH, kinds, templates, explain TOPIC [KIND]",
        argument: Some("[listing|map|draft|LEAF ARGS...|undo|revert|save [PATH]|reload|check|status|review|new PATH|kinds|templates|explain TOPIC [KIND]|revise|commit [--note T] [--name N]]"),
        requires_argument: false,
    },
    CommandSpec {
        id: "fit",
        title: "fit",
        description: "prepare a fit of the selected model and events as a request: its preview (the CLI's dry run) shows every setting, default or set, and what would be refused; `submit` submits it",
        argument: Some("[revision [REVISION VIEW]] [--FLAG VALUE...]"),
        requires_argument: false,
    },
    CommandSpec {
        id: "simulate",
        title: "simulate",
        description: "prepare a simulation of the selected model and events as a request (see `fit`)",
        argument: Some("[--FLAG VALUE...]"),
        requires_argument: false,
    },
    CommandSpec {
        id: "diagnostics",
        title: "diagnostics",
        description: "prepare a diagnostics run of the selected model and events as a request (see `fit`)",
        argument: Some("[--FLAG VALUE...]"),
        requires_argument: false,
    },
    CommandSpec {
        id: "evaluate-population",
        title: "evaluate-population",
        description: "prepare a population evaluation of the selected model and events as a request (see `fit`)",
        argument: Some("[--FLAG VALUE...]"),
        requires_argument: false,
    },
    CommandSpec {
        id: "request",
        title: "request",
        description: "show the analysis request being prepared, as the CLI's dry run resolves it; with a command (vpc, sir, fit-pipeline, identifiability, ...) prepare one for it over the selected model and events",
        argument: Some("[COMMAND [INPUT...] [--FLAG VALUE...]]"),
        requires_argument: false,
    },
    CommandSpec {
        id: "set",
        title: "set",
        description: "set an option of the request (set --max-iterations 50; set --bundle PATH for the result); the model and the data are not touched",
        argument: Some("--FLAG [VALUE...]"),
        requires_argument: true,
    },
    CommandSpec {
        id: "unset",
        title: "unset",
        description: "put an option of the request back to its default",
        argument: Some("--FLAG"),
        requires_argument: true,
    },
    CommandSpec {
        id: "submit",
        title: "submit",
        description: "submit the request as a detached job and open its monitor; once only, `submit again` makes a new attempt; --profile PATH runs it at the site an execution profile describes",
        argument: Some("[again] [--profile PATH]"),
        requires_argument: false,
    },
    CommandSpec {
        id: "result",
        title: "result",
        description: "open the selected job's result (its bundle, output or project run) once it is written",
        argument: None,
        requires_argument: false,
    },
    CommandSpec {
        id: "sync",
        title: "sync",
        description: "bring the selected job at another site up to date: its records copied back, the site's manager asked (raw beside normalized)",
        argument: None,
        requires_argument: false,
    },
    CommandSpec {
        id: "retrieve",
        title: "retrieve",
        description: "copy the ended remote job's result back, verified, and open it",
        argument: None,
        requires_argument: false,
    },
    CommandSpec {
        id: "project",
        title: "project",
        description: "run a `mantra project` leaf with the CLI's own arguments (init, add-model, add-data, add-view, ls, show, lineage, transform, ...); a submission is a request (`fit revision`)",
        argument: Some("LEAF ARGS..."),
        requires_argument: true,
    },
    CommandSpec {
        id: "ask",
        title: "ask",
        description: "ask the configured agent (`@TEXT` is the same): it answers with proposed commands, which run only when accepted",
        argument: Some("TEXT"),
        requires_argument: true,
    },
    CommandSpec {
        id: "accept",
        title: "accept",
        description: "run the agent's proposal N through the same dispatch as a typed command",
        argument: Some("N"),
        requires_argument: true,
    },
    CommandSpec {
        id: "reject",
        title: "reject",
        description: "set aside the agent's proposal N, or all of them",
        argument: Some("N|all"),
        requires_argument: true,
    },
    CommandSpec {
        id: "agent",
        title: "agent",
        description: "show the agent's last answer and its proposals",
        argument: None,
        requires_argument: false,
    },
    CommandSpec {
        id: "jobs",
        title: "jobs",
        description: "open the jobs root (the one given, the project's, or the user's)",
        argument: Some("[ROOT]"),
        requires_argument: false,
    },
    CommandSpec {
        id: "cancel",
        title: "cancel",
        description: "request the selected job's cancellation (its supervisor ends the command)",
        argument: None,
        requires_argument: false,
    },
    CommandSpec {
        id: "detach",
        title: "detach",
        description: "close the selected artifact here; a job keeps running",
        argument: None,
        requires_argument: false,
    },
    CommandSpec {
        id: "mark",
        title: "mark",
        description: "mark the selected project run for a comparison (the first mark is the reference A); `clear` unmarks all",
        argument: Some("[clear]"),
        requires_argument: false,
    },
    CommandSpec {
        id: "compare",
        title: "compare",
        description: "compare the marked project runs (reference first), or return to the comparison; `with` compares the reference with the selected run; then estimates, spectrum or subjects, next/prev or show LETTER for the candidate, open LETTER for a run, save [NAME] records it",
        argument: Some("[with|estimates|spectrum|subjects|next|prev|show LETTER|open LETTER|revise LETTER|save [NAME]|clear]"),
        requires_argument: false,
    },
    CommandSpec {
        id: "decide",
        title: "decide",
        description: "record a decision over the shown comparison: select A, B or an attempt id, or indeterminate, with the rationale",
        argument: Some("A|B|ATTEMPT|indeterminate RATIONALE"),
        requires_argument: true,
    },
    CommandSpec {
        id: "report",
        title: "report",
        description: "show a diagnostic record of this screen (state, commands run, the latest refusal), or write it to PATH; --full adds paths, subject ids and a replay script",
        argument: Some("[--full] [PATH]"),
        requires_argument: false,
    },
    CommandSpec {
        id: "search",
        title: "search",
        description: "filter the run list by name or command",
        argument: Some("TEXT"),
        requires_argument: false,
    },
    CommandSpec {
        id: "help",
        title: "help",
        description: "list the keys and commands",
        argument: None,
        requires_argument: false,
    },
    CommandSpec {
        id: "quit",
        title: "quit",
        description: "leave the workspace; a running job is not touched",
        argument: None,
        requires_argument: false,
    },
];

pub fn spec(id: &str) -> Option<&'static CommandSpec> {
    COMMANDS.iter().find(|c| c.id == id)
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Availability {
    Available,
    Unavailable(String),
}

/// What a suggestion row is: a command, an opened artifact (choosing it selects it and runs
/// nothing else), or a path on disk (choosing it fills the path and runs nothing).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SuggestionKind {
    Command,
    Artifact,
    Path,
    /// A word that is another command's here (`decision` is `decide`): it fills, never runs.
    Alias,
}

/// Words a user may reach for, and what they are here.
pub const ALIASES: [(&str, &str); 14] = [
    ("decision", "decide "),
    ("exit", "quit"),
    ("edit", "model "),
    ("estimate", "fit "),
    ("run", "fit "),
    ("load", "open "),
    ("find", "select "),
    ("preview", "request"),
    ("save", "bind save "),
    ("save", "model save"),
    ("save", "compare save "),
    ("write", "bind save "),
    ("undo", "model undo"),
    ("diff", "model draft"),
];

#[derive(Debug, Clone, PartialEq)]
pub struct Suggestion {
    pub spec: CommandSpec,
    pub availability: Availability,
    pub score: u32,
    pub kind: SuggestionKind,
    /// The whole input the row fills in, where it is not a bare command.
    pub fill: Option<String>,
    /// What the row shows after its command word, where it is not a bare command.
    pub detail: Option<String>,
}

impl Suggestion {
    /// A row that fills `fill` under the command `id`.
    pub fn filling(id: &str, kind: SuggestionKind, fill: String, detail: String) -> Option<Self> {
        Some(Self {
            spec: *spec(id)?,
            availability: Availability::Available,
            score: 0,
            kind,
            fill: Some(fill),
            detail: Some(detail),
        })
    }
}

/// The palette's one-line editor and its ranked suggestions.
pub struct Palette {
    pub input: String,
    pub cursor: usize,
    pub suggestions: Vec<Suggestion>,
    pub selected: usize,
    pub history: Vec<String>,
    /// The history entry the input shows while the arrows walk it; any edit leaves it.
    pub history_at: Option<usize>,
    /// Rows beyond the commands, listed after them: opened artifacts and paths, set by the
    /// workspace before each `refresh`.
    pub extras: Vec<Suggestion>,
    matcher: Matcher,
}

impl Default for Palette {
    fn default() -> Self {
        Self::new()
    }
}

impl Palette {
    pub fn new() -> Self {
        Self {
            input: String::new(),
            cursor: 0,
            suggestions: Vec::new(),
            selected: 0,
            history: Vec::new(),
            history_at: None,
            extras: Vec::new(),
            matcher: Matcher::new(Config::DEFAULT),
        }
    }

    pub fn insert(&mut self, c: char) {
        self.history_at = None;
        self.input.insert(self.cursor, c);
        self.cursor += c.len_utf8();
    }

    pub fn paste(&mut self, text: &str) {
        let text: String = text.chars().filter(|c| !c.is_control()).collect();
        self.history_at = None;
        self.input.insert_str(self.cursor, &text);
        self.cursor += text.len();
    }

    pub fn backspace(&mut self) {
        if self.cursor == 0 {
            return;
        }
        let previous = self.input[..self.cursor]
            .char_indices()
            .next_back()
            .map(|(i, _)| i)
            .unwrap_or(0);
        self.input.drain(previous..self.cursor);
        self.cursor = previous;
    }

    pub fn delete(&mut self) {
        if self.cursor >= self.input.len() {
            return;
        }
        let next = self.input[self.cursor..]
            .char_indices()
            .nth(1)
            .map(|(i, _)| self.cursor + i)
            .unwrap_or(self.input.len());
        self.input.drain(self.cursor..next);
    }

    pub fn left(&mut self) {
        self.cursor = self.input[..self.cursor]
            .char_indices()
            .next_back()
            .map(|(i, _)| i)
            .unwrap_or(0);
    }

    pub fn right(&mut self) {
        self.cursor = self.input[self.cursor..]
            .char_indices()
            .nth(1)
            .map(|(i, _)| self.cursor + i)
            .unwrap_or(self.input.len());
    }

    pub fn clear(&mut self) {
        self.input.clear();
        self.cursor = 0;
        self.selected = 0;
        self.history_at = None;
    }

    /// Deletes from the line's start to the cursor.
    pub fn kill_line(&mut self) {
        self.input.drain(..self.cursor);
        self.cursor = 0;
        self.history_at = None;
    }

    /// Where the word before the cursor starts: past the blanks before the cursor, then past
    /// the word's own characters.
    fn word_start(&self) -> usize {
        let before = &self.input[..self.cursor];
        let trimmed = before.trim_end();
        trimmed
            .char_indices()
            .rev()
            .find(|(_, c)| c.is_whitespace())
            .map(|(i, c)| i + c.len_utf8())
            .unwrap_or(0)
    }

    /// Where the word at or after the cursor ends.
    fn word_end(&self) -> usize {
        let after = &self.input[self.cursor..];
        let blanks = after.len() - after.trim_start().len();
        after[blanks..]
            .char_indices()
            .find(|(_, c)| c.is_whitespace())
            .map(|(i, _)| self.cursor + blanks + i)
            .unwrap_or(self.input.len())
    }

    /// Deletes the word before the cursor.
    pub fn kill_word(&mut self) {
        let start = self.word_start();
        self.input.drain(start..self.cursor);
        self.cursor = start;
        self.history_at = None;
    }

    pub fn word_left(&mut self) {
        self.cursor = self.word_start();
    }

    pub fn word_right(&mut self) {
        self.cursor = self.word_end();
    }

    /// Walks the history: `-1` to the entry before the one shown (the latest from an empty
    /// line), `1` to the one after, and past the latest back to an empty line. False where
    /// there is nothing that way.
    pub fn recall(&mut self, step: isize) -> bool {
        let next = match (self.history_at, step) {
            (None, s) if s < 0 => self.history.len().checked_sub(1),
            (None, _) => return false,
            (Some(0), s) if s < 0 => return false,
            (Some(at), s) if s < 0 => Some(at - 1),
            (Some(at), _) if at + 1 < self.history.len() => Some(at + 1),
            (Some(_), _) => None,
        };
        match next {
            Some(at) => {
                let text = self.history[at].clone();
                self.set(&text);
                self.history_at = Some(at);
            }
            None => self.clear(),
        }
        true
    }

    pub fn set(&mut self, text: &str) {
        self.input = text.to_string();
        self.cursor = self.input.len();
        self.selected = 0;
    }

    /// The command word and its argument.
    pub fn parsed(&self) -> (String, String) {
        let trimmed = self.input.trim_start();
        match trimmed.split_once(char::is_whitespace) {
            Some((word, rest)) => (word.to_string(), rest.trim().to_string()),
            None => (trimmed.to_string(), String::new()),
        }
    }

    /// Ranks the commands against the typed word: available ones first, then by match score;
    /// with nothing typed, every command in registry order. `availability` says which can run.
    pub fn refresh(&mut self, availability: &dyn Fn(&str) -> Availability) {
        let (word, _) = self.parsed();
        let mut suggestions: Vec<Suggestion> = if word.is_empty() {
            COMMANDS
                .iter()
                .map(|spec| Suggestion {
                    spec: *spec,
                    availability: availability(spec.id),
                    score: 0,
                    kind: SuggestionKind::Command,
                    fill: None,
                    detail: None,
                })
                .collect()
        } else {
            let pattern = Pattern::parse(&word, CaseMatching::Ignore, Normalization::Smart);
            let matched = pattern.match_list(COMMANDS.iter().map(|c| c.id), &mut self.matcher);
            matched
                .into_iter()
                .filter_map(|(id, score)| spec(id).map(|spec| (spec, score)))
                .map(|(spec, score)| Suggestion {
                    spec: *spec,
                    availability: availability(spec.id),
                    score,
                    kind: SuggestionKind::Command,
                    fill: None,
                    detail: None,
                })
                .collect()
        };
        let index = |s: &Suggestion| COMMANDS.iter().position(|c| c.id == s.spec.id);
        suggestions.sort_by(|a, b| {
            let avail = |s: &Suggestion| matches!(s.availability, Availability::Available);
            avail(b)
                .cmp(&avail(a))
                .then(b.score.cmp(&a.score))
                .then(if word.is_empty() {
                    // Nothing typed: the registry's order, as the help lists them.
                    index(a).cmp(&index(b))
                } else {
                    a.spec.id.cmp(b.spec.id)
                })
        });
        if !word.is_empty() {
            // An exact command word stays first whatever its availability, so Enter means
            // what was typed.
            if let Some(index) = suggestions.iter().position(|s| s.spec.id == word) {
                let exact = suggestions.remove(index);
                suggestions.insert(0, exact);
            }
        }
        if suggestions.is_empty() && !word.is_empty() {
            let lower = word.to_lowercase();
            suggestions.extend(
                ALIASES
                    .iter()
                    .filter(|(alias, _)| *alias == lower)
                    .filter_map(|(_, fill)| {
                        let id = fill.split_whitespace().next()?;
                        Suggestion::filling(
                            id,
                            SuggestionKind::Alias,
                            fill.to_string(),
                            format!("`{word}` is `{}` here", fill.trim()),
                        )
                    }),
            );
        }
        suggestions.extend(self.extras.iter().cloned());
        self.suggestions = suggestions;
        if self.selected >= self.suggestions.len() {
            self.selected = 0;
        }
    }

    pub fn select_next(&mut self) {
        if !self.suggestions.is_empty() {
            self.selected = (self.selected + 1) % self.suggestions.len();
        }
    }

    pub fn select_prev(&mut self) {
        if !self.suggestions.is_empty() {
            self.selected = (self.selected + self.suggestions.len() - 1) % self.suggestions.len();
        }
    }

    /// Whether the highlighted suggestion would change the input: something is typed, and the
    /// highlighted command is not the typed word itself.
    pub fn completable(&self) -> bool {
        let (word, _) = self.parsed();
        !word.is_empty()
            && self
                .suggestions
                .get(self.selected)
                .is_some_and(|s| match &s.fill {
                    Some(fill) => fill != &self.input,
                    None => s.spec.id != word,
                })
    }

    /// The kind of the highlighted row.
    pub fn selected_kind(&self) -> Option<SuggestionKind> {
        self.suggestions.get(self.selected).map(|s| s.kind)
    }

    /// Fills the input with the highlighted command: its id in place of the typed word, the
    /// typed argument kept, and one space after a command that takes an argument and has none
    /// yet. Returns the command filled in.
    pub fn complete(&mut self) -> Option<CommandSpec> {
        let selected = self.suggestions.get(self.selected)?;
        let spec = selected.spec;
        if let Some(fill) = selected.fill.clone() {
            self.set(&fill);
            return Some(spec);
        }
        let (_, argument) = self.parsed();
        let text = if argument.is_empty() {
            if spec.argument.is_some() {
                format!("{} ", spec.id)
            } else {
                spec.id.to_string()
            }
        } else {
            format!("{} {argument}", spec.id)
        };
        self.set(&text);
        Some(spec)
    }

    /// The command Enter runs: the typed word's argument with the selected suggestion's id when
    /// the typed word is a prefix of it, else exactly what was typed.
    pub fn resolve(&self) -> Option<(String, String)> {
        let (word, argument) = self.parsed();
        if word.is_empty() {
            return None;
        }
        let selected = self.suggestions.get(self.selected)?;
        if selected.spec.id == word || spec(&word).is_none() {
            Some((selected.spec.id.to_string(), argument))
        } else {
            Some((word, argument))
        }
    }

    pub fn remember(&mut self) {
        // A command run twice in a row is one entry to walk past.
        if !self.input.trim().is_empty() && self.history.last() != Some(&self.input) {
            self.history.push(self.input.clone());
        }
        self.history_at = None;
    }
}

/// Whether a backslash, followed by `next` and inside the quote `quote` (if any), takes `next` as
/// it is. On unix it does, outside quotes and inside double quotes, as a shell reads it. On
/// Windows a backslash separates a path's names (issue #369): it escapes only whitespace or a
/// quote outside quotes, and nothing inside them, so `C:\a b\c` is written `C:\a\ b\c` or quoted.
#[cfg(windows)]
fn escapes(quote: Option<char>, next: Option<char>) -> bool {
    quote.is_none() && next.is_some_and(|c| c.is_whitespace() || matches!(c, '"' | '\''))
}

/// The unix reading of [`escapes`]: outside quotes and inside double quotes.
#[cfg(not(windows))]
fn escapes(quote: Option<char>, _next: Option<char>) -> bool {
    matches!(quote, None | Some('"'))
}

/// Splits a command's argument into words the way a shell reads them: whitespace separates,
/// double or single quotes keep it, a backslash takes the next character as it is (on Windows,
/// only a whitespace or quote character; [`escapes`]). An unterminated quote is refused rather
/// than guessed at.
pub fn split_arguments(text: &str) -> Result<Vec<String>, String> {
    let mut words = Vec::new();
    let mut word = String::new();
    let mut started = false;
    let mut quote: Option<char> = None;
    let mut chars = text.chars().peekable();
    while let Some(c) = chars.next() {
        match (quote, c) {
            (Some(q), c) if c == q => quote = None,
            (_, '\\') if escapes(quote, chars.peek().copied()) => match chars.next() {
                Some(next) => {
                    word.push(next);
                    started = true;
                }
                None => return Err("a backslash at the end escapes nothing".into()),
            },
            (Some(_), c) => word.push(c),
            (None, '"' | '\'') => {
                quote = Some(c);
                started = true;
            }
            (None, c) if c.is_whitespace() => {
                if started {
                    words.push(std::mem::take(&mut word));
                    started = false;
                }
            }
            (None, c) => {
                word.push(c);
                started = true;
            }
        }
    }
    if let Some(q) = quote {
        return Err(format!("a {q} quote is not closed"));
    }
    if started {
        words.push(word);
    }
    Ok(words)
}

/// Where the last word of `input` starts, and that word with its quotes and escapes read: the
/// piece a path completion replaces. A word still inside an open quote is the last word.
pub fn last_word(input: &str) -> (usize, String) {
    let mut start = input.len();
    let mut word = String::new();
    let mut in_word = false;
    let mut quote: Option<char> = None;
    let mut chars = input.char_indices().peekable();
    while let Some((i, c)) = chars.next() {
        if !in_word && !c.is_whitespace() {
            in_word = true;
            start = i;
            word.clear();
        }
        match (quote, c) {
            (Some(q), c) if c == q => quote = None,
            (_, '\\') if escapes(quote, chars.peek().map(|&(_, next)| next)) => {
                if let Some((_, next)) = chars.next() {
                    word.push(next);
                }
            }
            (Some(_), c) => word.push(c),
            (None, '"' | '\'') => quote = Some(c),
            (None, c) if c.is_whitespace() => {
                in_word = false;
                start = input.len();
                word.clear();
            }
            (None, c) => word.push(c),
        }
    }
    (start, word)
}

/// A path written so [`split_arguments`] reads it back as one word (on Windows a backslash is
/// left as it is: it separates the path's names).
pub fn escape_word(text: &str) -> String {
    let mut out = String::new();
    for c in text.chars() {
        if c.is_whitespace() || matches!(c, '"' | '\'') || (c == '\\' && !cfg!(windows)) {
            out.push('\\');
        }
        out.push(c);
    }
    out
}

/// The outcome of completing a partial path against the filesystem.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PathCompletion {
    /// The partial path extended to what every match shares (a lone directory ends in `/`).
    pub completed: String,
    /// The matching names, sorted.
    pub matches: Vec<String>,
}

/// Completes `partial` to the longest prefix its matches share. `None` where the directory
/// does not read.
pub fn complete_path(partial: &str) -> Option<PathCompletion> {
    // On Windows a backslash separates names as well as a slash does.
    let separator = |c: char| c == '/' || (cfg!(windows) && c == '\\');
    let (directory, prefix) = match partial.rfind(separator) {
        Some(i) => (&partial[..=i], &partial[i + 1..]),
        None => ("", partial),
    };
    let read_from = if directory.is_empty() { "." } else { directory };
    let mut matches: Vec<(String, bool)> = std::fs::read_dir(read_from)
        .ok()?
        .filter_map(|e| e.ok())
        .filter_map(|e| {
            let name = e.file_name().to_string_lossy().into_owned();
            (name.starts_with(prefix) && (!name.starts_with('.') || prefix.starts_with('.')))
                .then(|| (name, e.path().is_dir()))
        })
        .collect();
    matches.sort();
    let mut shared: String = matches.first().map(|m| m.0.clone()).unwrap_or_default();
    for (name, _) in &matches {
        let common = shared
            .char_indices()
            .zip(name.chars())
            .take_while(|((_, a), b)| a == b)
            .last()
            .map(|((i, a), _)| i + a.len_utf8())
            .unwrap_or(0);
        shared.truncate(common);
    }
    let completed = match matches.as_slice() {
        [] => partial.to_string(),
        [(name, true)] => format!("{directory}{name}/"),
        _ => format!("{directory}{shared}"),
    };
    Some(PathCompletion {
        completed,
        matches: matches.into_iter().map(|m| m.0).collect(),
    })
}
