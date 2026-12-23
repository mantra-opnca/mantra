//! The palette: suggestions, path completion, its keys and its drawing.

use super::*;

impl App {
    /// The palette's rows beyond the commands: the opened artifacts the typed text names
    /// (choosing one selects it), or the paths the argument being typed could be.
    pub(super) fn palette_extras(&self) -> Vec<crate::command::Suggestion> {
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
    pub(super) fn path_argument(&self) -> Option<(usize, String)> {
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

    /// Tab after `open `: completes the path being typed from the filesystem, to what every
    /// match shares, and says how many there are. False where the palette is not on an `open`
    /// argument, so Tab keeps its other meanings.
    pub(super) fn complete_open_path(&mut self) -> bool {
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
    pub(super) fn run_palette(&mut self) {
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

    pub(super) fn handle_palette(&mut self, action: Action) {
        match action {
            // `?` with nothing typed is the footer's help, not a character to type.
            Action::Char('?') if self.palette.input.trim().is_empty() => {
                self.help = true;
                self.help_scroll = 0;
            }
            // With nothing typed and no list shown, Up walks back through what was run; while
            // an entry is shown the arrows keep walking.
            Action::Up
                if (self.palette.input.is_empty() && !self.palette_list
                    || self.palette.history_at.is_some())
                    && self.palette.recall(-1) =>
            {
                self.refresh_palette();
            }
            Action::Down if self.palette.history_at.is_some() => {
                self.palette.recall(1);
                self.refresh_palette();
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
                // Rows are numbered from 1: `0` is no row.
                let index = (d as usize - '0' as usize).wrapping_sub(1);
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
            Action::KillLine => {
                self.palette.kill_line();
                self.refresh_palette();
            }
            Action::KillWord => {
                self.palette.kill_word();
                self.refresh_palette();
            }
            Action::WordLeft => self.palette.word_left(),
            Action::WordRight => self.palette.word_right(),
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

    pub(super) fn render_palette(&self, frame: &mut Frame, area: Rect, suggestion_rows: u16) {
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
        self.regions.palette.set(area);
        self.regions.suggestion_rows.set(RowSpan::default());
        if let Some((typed, hint)) = self.search_line() {
            // A panel's search is typed here, with where it stands beside it.
            let width = input_area.width as usize;
            let typed = clip(&typed, width.saturating_sub(1));
            let used = typed.chars().count();
            let hint = clip(&hint, width.saturating_sub(used + 2));
            let pad = width.saturating_sub(used + hint.chars().count() + 1);
            frame.render_widget(
                Paragraph::new(Line::from(vec![
                    Span::styled(typed, theme.accent()),
                    Span::raw(" ".repeat(pad)),
                    Span::styled(hint, theme.dim()),
                ])),
                input_area,
            );
            frame.set_cursor_position(Position::new(
                (input_area.x + used as u16).min(input_area.right().saturating_sub(1)),
                input_area.y,
            ));
            return;
        }
        // A line longer than the box shows the part around the cursor.
        let room = (input_area.width as usize).saturating_sub(3).max(1);
        let before = self.palette.input[..self.palette.cursor].chars().count();
        let total = self.palette.input.chars().count();
        let skipped = if total > room {
            before.saturating_sub(room - 1).min(total - room)
        } else {
            0
        };
        let shown_input: String = self
            .palette
            .input
            .chars()
            .skip(skipped)
            .take(room)
            .collect();
        let mut spans = vec![
            Span::styled(
                if skipped > 0 {
                    theme.glyph("‹ ", "< ")
                } else {
                    "> "
                },
                theme.accent(),
            ),
            Span::raw(shown_input),
        ];
        if total > room {
            // No hint or ghost beside a line that fills the box.
        } else if !focused {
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
                    "↑↓ ←→ scroll · / search · Home top · M listing/map · v view"
                }
                (Focus::Plot | Focus::Events, false) if matches!(self.view, MainView::Model(_)) => {
                    "up/down left/right scroll - / search - Home top - M listing/map - v view"
                }
                (Focus::Runs, true) => {
                    "↑↓ select · Enter details · / search · v view · n/p subject · q quit"
                }
                (Focus::Runs, false) => {
                    "up/down select - Enter details - / search - v view - n/p subject - q quit"
                }
                (Focus::Events, true) => "↑↓ records · / search · Enter select subject · n/p subject",
                (Focus::Events, false) => {
                    "up/down records - / search - Enter select subject - n/p subject"
                }
                (Focus::Plot, true) => {
                    "←→ cursor · +/- zoom · </> pan · 0 reset · v view · o/t/f/s/e views · l log"
                }
                (Focus::Plot, false) => {
                    "left/right cursor - +/- zoom - </> pan - 0 reset - v view - o/t/f/s/e views - l log"
                }
                (Focus::Details, true) => "↑↓ PgUp PgDn scroll · / search · g G top and end",
                (Focus::Details, false) => "up/down PgUp PgDn scroll - / search - g G top and end",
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
                        "type a command: fit, open, compare, model, decide, help{} {} Enter lists every one {} Tab to the panels, where keys like m, C and n act",
                        // A configured agent is one more thing the palette takes.
                        if self.agent.is_some() {
                            ", or @ and a question for the agent"
                        } else {
                            ""
                        },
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
            let cursor_x = input_area.x + 2 + (before - skipped) as u16;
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
            self.regions.suggestion_rows.set(RowSpan {
                y: suggestions_area.y,
                first,
                count: lines.len(),
            });
            frame.render_widget(Paragraph::new(lines), suggestions_area);
        }
    }

    /// The highlighted command's remainder after what is typed, with its argument's name:
    /// shown dimmed after the palette's cursor.
    /// Whether the command list drops below the palette's input.
    pub fn palette_list_shown(&self) -> bool {
        self.focus == Focus::Palette
            && !self.help
            && (self.palette_list || !self.palette.input.trim().is_empty())
    }

    pub(super) fn palette_ghost(&self) -> Option<String> {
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
