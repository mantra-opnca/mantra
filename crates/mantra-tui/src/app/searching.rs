//! `/` in a panel: a text search over what the panel holds. In a strip it moves the cursor
//! between the rows that match; in a page of text (the inspector, a model, request or result
//! page, the help) it scrolls between the lines that match and marks them. The runs keep
//! their own filter (`search TEXT`).

use super::*;

/// What a search runs over.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SearchTarget {
    Strip,
    Page,
    Details,
    Help,
}

impl SearchTarget {
    fn word(self) -> &'static str {
        match self {
            SearchTarget::Strip => "rows",
            SearchTarget::Page => "this page",
            SearchTarget::Details => "the details",
            SearchTarget::Help => "the help",
        }
    }
}

/// A search being typed or stepped through.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PanelSearch {
    pub target: SearchTarget,
    pub query: String,
    /// Which of the matches the panel is on.
    pub current: usize,
}

impl App {
    /// Opens the search of the focused panel, or says why it has none.
    pub(super) fn open_search(&mut self) {
        let target = if self.help {
            SearchTarget::Help
        } else {
            match self.focus {
                Focus::Runs | Focus::Palette => {
                    self.focus = Focus::Palette;
                    self.palette.set("search ");
                    self.refresh_palette();
                    return;
                }
                Focus::Details => SearchTarget::Details,
                Focus::Plot | Focus::Events if self.view_is_page() => SearchTarget::Page,
                Focus::Plot | Focus::Events if self.view == MainView::Monitor => {
                    self.set_status(
                        "search: the progress records have no text search; the details and every other table do",
                        StateKind::Neutral,
                    );
                    return;
                }
                Focus::Plot | Focus::Events => SearchTarget::Strip,
            }
        };
        self.search = Some(PanelSearch {
            target,
            query: String::new(),
            current: 0,
        });
        self.set_status(
            format!(
                "search {}: type the text; Enter next, {} previous, Esc closes",
                target.word(),
                self.theme.glyph("↑", "Up")
            ),
            StateKind::Neutral,
        );
    }

    /// The text of every row the strip lists, in its order, lower-cased.
    fn strip_texts(&self) -> Vec<String> {
        if self.strip_is_comparison() {
            views::compare::rows(self)
                .2
                .into_iter()
                .map(|row| row.label.to_lowercase())
                .collect()
        } else if self.strip_is_records() {
            views::records::texts(self)
        } else {
            self.filtered_records()
                .iter()
                .map(|record| views::events::row_text(record).to_lowercase())
                .collect()
        }
    }

    /// The rows or lines the search matches, in order.
    pub(crate) fn search_matches(&self) -> Vec<usize> {
        let Some(search) = &self.search else {
            return Vec::new();
        };
        let query = search.query.to_lowercase();
        if query.is_empty() {
            return Vec::new();
        }
        let of = |lines: &[String]| {
            lines
                .iter()
                .enumerate()
                .filter(|(_, line)| line.to_lowercase().contains(&query))
                .map(|(index, _)| index)
                .collect::<Vec<_>>()
        };
        match search.target {
            SearchTarget::Strip => of(&self.strip_texts()),
            SearchTarget::Page => of(&self.regions.page_text.borrow()),
            SearchTarget::Details => of(&self.regions.details_text.borrow()),
            SearchTarget::Help => of(&self.regions.help_text.borrow()),
        }
    }

    /// The line of the panel `target` the search is on, and its query: what a page marks.
    pub(crate) fn search_mark(&self, target: SearchTarget) -> Option<(String, Option<usize>)> {
        let search = self.search.as_ref().filter(|s| s.target == target)?;
        if search.query.is_empty() {
            return None;
        }
        let matches = self.search_matches();
        Some((
            search.query.to_lowercase(),
            matches.get(search.current).copied(),
        ))
    }

    /// Puts the panel on the match `step` away from the current one (0: the first at or after
    /// where the panel is) and says which it is.
    fn search_go(&mut self, step: isize) {
        let matches = self.search_matches();
        let Some(search) = &mut self.search else {
            return;
        };
        if search.query.is_empty() {
            return;
        }
        if matches.is_empty() {
            let text = format!(
                "no match for `{}` in {}",
                search.query,
                search.target.word()
            );
            self.set_status(text, StateKind::Warn);
            return;
        }
        let target = search.target;
        let position = match target {
            SearchTarget::Strip => self.events_cursor,
            SearchTarget::Page => self.model_scroll.0 as usize,
            SearchTarget::Details => self.details_scroll as usize,
            SearchTarget::Help => self.help_scroll as usize,
        };
        let count = matches.len() as isize;
        let current = if step == 0 {
            matches
                .iter()
                .position(|index| *index >= position)
                .unwrap_or(0) as isize
        } else {
            (search.current as isize + step).rem_euclid(count)
        };
        search.current = current as usize;
        let index = matches[current as usize];
        let query = search.query.clone();
        // A line found is shown with a line of what comes before it.
        let line = index.saturating_sub(1).min(u16::MAX as usize) as u16;
        match target {
            SearchTarget::Strip => self.move_events(index as isize - self.events_cursor as isize),
            SearchTarget::Page => self.model_scroll.0 = line,
            SearchTarget::Details => self.details_scroll = line,
            SearchTarget::Help => self.help_scroll = line,
        }
        self.set_status(
            format!("`{query}`: match {} of {count}", current + 1),
            StateKind::Neutral,
        );
    }

    pub(super) fn handle_search(&mut self, action: Action) {
        let Some(search) = &mut self.search else {
            return;
        };
        match action {
            Action::Char(c) => {
                search.query.push(c);
                self.search_go(0);
            }
            Action::Paste(text) => {
                search
                    .query
                    .extend(text.chars().filter(|c| !c.is_control()));
                self.search_go(0);
            }
            Action::Backspace => {
                search.query.pop();
                self.search_go(0);
            }
            Action::KillLine | Action::KillWord => search.query.clear(),
            Action::Enter | Action::Down => self.search_go(1),
            Action::Up => self.search_go(-1),
            Action::Escape => {
                self.search = None;
                self.set_status("", StateKind::Neutral);
            }
            _ => {}
        }
        self.clamp_scroll();
    }

    /// The search line the palette's box shows while a search is open.
    pub(super) fn search_line(&self) -> Option<(String, String)> {
        let search = self.search.as_ref()?;
        let matches = self.search_matches();
        let dot = self.theme.glyph("·", "-");
        let place = if search.query.is_empty() {
            format!("search {}", search.target.word())
        } else if matches.is_empty() {
            "no match".to_string()
        } else {
            format!(
                "match {} of {}",
                search.current.min(matches.len() - 1) + 1,
                matches.len()
            )
        };
        Some((
            format!("/{}", search.query),
            format!(
                "{place} {dot} Enter next {dot} {} previous {dot} Esc closes",
                self.theme.glyph("↑", "Up")
            ),
        ))
    }
}
