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
}

pub const COMMANDS: &[CommandSpec] = &[
    CommandSpec {
        id: "open",
        title: "open",
        description:
            "open a bundle, a model and events pair, a fit output, a progress file or a jobs root",
        argument: Some("PATH [EVENTS]"),
    },
    CommandSpec {
        id: "refresh",
        title: "refresh",
        description: "re-read every opened path",
        argument: None,
    },
    CommandSpec {
        id: "runs",
        title: "runs",
        description: "focus the run list",
        argument: None,
    },
    CommandSpec {
        id: "events",
        title: "events",
        description: "focus the event table",
        argument: None,
    },
    CommandSpec {
        id: "plot",
        title: "plot",
        description: "show a plot: observations, timeline, fit (the trace), simulation, residuals or shrinkage",
        argument: Some("observations|timeline|fit|simulation|residuals|shrinkage"),
    },
    CommandSpec {
        id: "details",
        title: "details",
        description: "focus the details pane",
        argument: None,
    },
    CommandSpec {
        id: "monitor",
        title: "monitor",
        description: "show the live monitor of the selected progress stream or job",
        argument: None,
    },
    CommandSpec {
        id: "subject",
        title: "subject",
        description: "select a subject by id, or the next or previous one",
        argument: Some("ID|next|prev|all"),
    },
    CommandSpec {
        id: "replicate",
        title: "replicate",
        description: "select a simulation replicate by number, or the next or previous one",
        argument: Some("N|next|prev|all"),
    },
    CommandSpec {
        id: "residual",
        title: "residual",
        description: "choose the residual drawn (cwres, npde, iwres, wres, res, ires, dev_res, geodesic) and its axis",
        argument: Some("KIND [time|prediction]"),
    },
    CommandSpec {
        id: "log",
        title: "log",
        description: "toggle a log scale on the plot's y axis",
        argument: None,
    },
    CommandSpec {
        id: "jobs",
        title: "jobs",
        description: "open the jobs root (the one given, the project's, or the user's)",
        argument: Some("[ROOT]"),
    },
    CommandSpec {
        id: "cancel",
        title: "cancel",
        description: "request the selected job's cancellation (its supervisor ends the command)",
        argument: None,
    },
    CommandSpec {
        id: "detach",
        title: "detach",
        description: "close the selected artifact here; a job keeps running",
        argument: None,
    },
    CommandSpec {
        id: "search",
        title: "search",
        description: "filter the run list by name or command",
        argument: Some("TEXT"),
    },
    CommandSpec {
        id: "help",
        title: "help",
        description: "list the keys and commands",
        argument: None,
    },
    CommandSpec {
        id: "quit",
        title: "quit",
        description: "leave the workspace; a running job is not touched",
        argument: None,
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

#[derive(Debug, Clone, PartialEq)]
pub struct Suggestion {
    pub spec: CommandSpec,
    pub availability: Availability,
    pub score: u32,
}

/// The palette's one-line editor and its ranked suggestions.
pub struct Palette {
    pub input: String,
    pub cursor: usize,
    pub suggestions: Vec<Suggestion>,
    pub selected: usize,
    pub history: Vec<String>,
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
            matcher: Matcher::new(Config::DEFAULT),
        }
    }

    pub fn insert(&mut self, c: char) {
        self.input.insert(self.cursor, c);
        self.cursor += c.len_utf8();
    }

    pub fn paste(&mut self, text: &str) {
        let text: String = text.chars().filter(|c| !c.is_control()).collect();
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
                })
                .collect()
        };
        suggestions.sort_by(|a, b| {
            let avail = |s: &Suggestion| matches!(s.availability, Availability::Available);
            avail(b)
                .cmp(&avail(a))
                .then(b.score.cmp(&a.score))
                .then(a.spec.id.cmp(b.spec.id))
        });
        if !word.is_empty() {
            // An exact command word stays first whatever its availability, so Enter means
            // what was typed.
            if let Some(index) = suggestions.iter().position(|s| s.spec.id == word) {
                let exact = suggestions.remove(index);
                suggestions.insert(0, exact);
            }
        }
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
        if !self.input.trim().is_empty() {
            self.history.push(self.input.clone());
        }
    }
}
