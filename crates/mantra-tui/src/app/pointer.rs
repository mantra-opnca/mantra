//! The mouse: a click focuses the panel under it and selects the row, the suggestion, the plot
//! marker or the footer's key it is on; the wheel scrolls the panel under the pointer without
//! moving the focus. Where each thing was drawn is recorded by the frame that drew it
//! (`Regions`), so a click reads the screen the user saw. A command a click runs goes through
//! `App::dispatch` with the source `mouse`.

use super::*;
use std::cell::{Cell, RefCell};

/// A run of table rows on the screen: the first row's `y`, the index it shows and how many.
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct RowSpan {
    pub y: u16,
    pub first: usize,
    pub count: usize,
}

impl RowSpan {
    fn index_at(&self, y: u16) -> Option<usize> {
        let offset = y.checked_sub(self.y)? as usize;
        (offset < self.count).then_some(self.first + offset)
    }
}

/// What a click on a footer hint does.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Hint {
    Quit,
    Help,
    Palette,
    NextPanel,
    NextView,
    Back,
}

/// The plot's canvas and the data range across it.
#[derive(Debug, Clone, Copy)]
pub(crate) struct PlotGeometry {
    pub canvas: Rect,
    pub x: (f64, f64),
}

/// Where the last frame drew each panel and its rows, and the text of its pages.
#[derive(Default)]
pub(crate) struct Regions {
    pub runs: Cell<Rect>,
    /// The main column's upper part: the plot, or a whole page.
    pub plot: Cell<Rect>,
    pub strip: Cell<Rect>,
    pub details: Cell<Rect>,
    pub palette: Cell<Rect>,
    pub overlay: Cell<Rect>,
    /// Each listed run's rows: first `y`, one past the last, and its index among the opened.
    pub run_rows: RefCell<Vec<(u16, u16, usize)>>,
    pub strip_rows: Cell<RowSpan>,
    pub suggestion_rows: Cell<RowSpan>,
    pub plot_geometry: Cell<Option<PlotGeometry>>,
    /// The footer's key hints: first column, one past the last, what a click does.
    pub hints: RefCell<Vec<(u16, u16, Hint)>>,
    pub footer_y: Cell<u16>,
    /// The panel strip of a one-column screen: its row, and each panel's columns.
    pub tabs_y: Cell<Option<u16>>,
    pub tabs: RefCell<Vec<(u16, u16, Focus)>>,
    /// The wrapped lines the last frame drew in the inspector, the main page and the help.
    pub details_text: RefCell<Vec<String>>,
    pub page_text: RefCell<Vec<String>>,
    pub help_text: RefCell<Vec<String>>,
}

impl Regions {
    /// Forgets the last frame: what a frame does not draw cannot be clicked.
    pub fn reset(&self) {
        for rect in [
            &self.runs,
            &self.plot,
            &self.strip,
            &self.details,
            &self.palette,
            &self.overlay,
        ] {
            rect.set(Rect::default());
        }
        self.run_rows.borrow_mut().clear();
        self.strip_rows.set(RowSpan::default());
        self.suggestion_rows.set(RowSpan::default());
        self.plot_geometry.set(None);
        self.hints.borrow_mut().clear();
        self.tabs.borrow_mut().clear();
        self.tabs_y.set(None);
        self.page_text.borrow_mut().clear();
    }
}

fn within(rect: Rect, x: u16, y: u16) -> bool {
    rect.contains(Position::new(x, y))
}

/// The lines a wheel notch moves a page of text.
const WHEEL_LINES: u16 = 3;

impl App {
    /// The rows one PageUp or PageDown moves in the focused panel: what the panel shows, less
    /// a row kept for context.
    pub(super) fn page(&self) -> isize {
        let rows = |rect: Rect, chrome: u16| rect.height.saturating_sub(chrome) as isize;
        let regions = &self.regions;
        let shown = if self.help || self.report.is_some() {
            rows(regions.overlay.get(), 2)
        } else {
            match self.focus {
                // A run takes two or three lines of the list.
                Focus::Runs => rows(regions.runs.get(), 2) / 3,
                Focus::Details => rows(regions.details.get(), 2),
                Focus::Plot | Focus::Events if self.view_is_page() => rows(regions.plot.get(), 2),
                Focus::Events => rows(regions.strip.get(), 3),
                Focus::Plot => 11,
                Focus::Palette => SUGGESTION_ROWS as isize,
            }
        };
        if shown <= 0 {
            // Before the first frame: a third of the screen.
            return (self.size.1 as isize / 3).max(5);
        }
        (shown - 1).max(1)
    }

    /// Whether the main column is one page of text.
    pub(crate) fn view_is_page(&self) -> bool {
        matches!(
            self.view,
            MainView::Model(_) | MainView::Request | MainView::Agent | MainView::Result
        )
    }

    pub(super) fn handle_pointer(&mut self, action: Action) {
        match action {
            Action::Click(x, y) => self.click(x, y),
            Action::WheelUp(x, y) => self.wheel(x, y, -1),
            Action::WheelDown(x, y) => self.wheel(x, y, 1),
            _ => {}
        }
        self.clamp_scroll();
    }

    fn wheel(&mut self, x: u16, y: u16, direction: isize) {
        let lines = |offset: u16| {
            if direction < 0 {
                offset.saturating_sub(WHEEL_LINES)
            } else {
                offset.saturating_add(WHEEL_LINES)
            }
        };
        if self.report.is_some() {
            if let Some((_, _, scroll)) = &mut self.report {
                *scroll = lines(*scroll);
            }
            return;
        }
        if self.help {
            self.help_scroll = lines(self.help_scroll);
            return;
        }
        let regions = &self.regions;
        if within(regions.palette.get(), x, y) {
            if self.palette_list_shown() {
                if direction < 0 {
                    self.palette.select_prev();
                } else {
                    self.palette.select_next();
                }
            }
        } else if within(regions.runs.get(), x, y) {
            self.select_run(direction);
        } else if within(regions.details.get(), x, y) {
            self.details_scroll = lines(self.details_scroll);
        } else if within(regions.strip.get(), x, y) {
            if self.view == MainView::Monitor {
                self.monitor_move(direction * WHEEL_LINES as isize);
            } else {
                self.move_events(direction * WHEEL_LINES as isize);
            }
        } else if within(regions.plot.get(), x, y) {
            if self.view_is_page() {
                self.model_scroll.0 = lines(self.model_scroll.0);
            } else {
                self.move_cursor(direction);
            }
        }
    }

    fn click(&mut self, x: u16, y: u16) {
        // An overlay covers the panels: a click outside it closes it, one inside does nothing.
        if self.help || self.report.is_some() {
            if !within(self.regions.overlay.get(), x, y) {
                self.help = false;
                self.report = None;
            }
            return;
        }
        self.search = None;
        if y == self.regions.footer_y.get() {
            let hint = self
                .regions
                .hints
                .borrow()
                .iter()
                .find(|(from, to, _)| (*from..*to).contains(&x))
                .map(|(_, _, hint)| *hint);
            match hint {
                Some(Hint::Quit) => self.quit = true,
                Some(Hint::Help) => {
                    self.help = true;
                    self.help_scroll = 0;
                }
                Some(Hint::Palette) => {
                    self.focus = Focus::Palette;
                    self.palette_list = true;
                    self.refresh_palette();
                }
                Some(Hint::NextPanel) => {
                    self.focus = self.focus.next();
                    if self.focus == Focus::Palette {
                        self.refresh_palette();
                    }
                }
                Some(Hint::NextView) => {
                    self.dispatch("plot", "next", "mouse");
                }
                Some(Hint::Back) => self.escape(),
                None => {}
            }
            return;
        }
        if self.regions.tabs_y.get() == Some(y) {
            let tab = self
                .regions
                .tabs
                .borrow()
                .iter()
                .find(|(from, to, _)| (*from..*to).contains(&x))
                .map(|(_, _, focus)| *focus);
            if let Some(focus) = tab {
                self.focus = focus;
            }
            return;
        }
        if within(self.regions.palette.get(), x, y) {
            let row = self
                .regions
                .suggestion_rows
                .get()
                .index_at(y)
                .filter(|_| self.palette_list_shown());
            self.focus = Focus::Palette;
            match row {
                // A suggestion is filled as its number or Tab fills it; nothing runs.
                Some(index) if index < self.palette.suggestions.len() => {
                    self.palette.selected = index;
                    if !self.complete_open_path() {
                        if let Some(spec) = self.palette.complete() {
                            self.set_status(
                                match spec.argument {
                                    Some(what) => format!("{}: type its {what}", spec.id),
                                    None => format!("{}: Enter runs it", spec.id),
                                },
                                StateKind::Neutral,
                            );
                        }
                    }
                    self.refresh_palette();
                }
                _ => self.refresh_palette(),
            }
            return;
        }
        if within(self.regions.runs.get(), x, y) {
            self.focus = Focus::Runs;
            let run = self
                .regions
                .run_rows
                .borrow()
                .iter()
                .find(|(from, to, _)| (*from..*to).contains(&y))
                .map(|(_, _, index)| *index);
            if let Some(index) = run.filter(|index| *index != self.selected) {
                self.dispatch("select", &(index + 1).to_string(), "mouse");
                self.focus = Focus::Runs;
            }
            return;
        }
        if within(self.regions.details.get(), x, y) {
            self.focus = Focus::Details;
            return;
        }
        if within(self.regions.strip.get(), x, y) {
            self.focus = Focus::Events;
            if let Some(index) = self.regions.strip_rows.get().index_at(y) {
                if self.view == MainView::Monitor {
                    let sequences = self.monitor_sequences();
                    let current = self
                        .monitor_hold
                        .and_then(|held| sequences.iter().position(|s| *s == held))
                        .unwrap_or(sequences.len().saturating_sub(1));
                    self.monitor_move(index as isize - current as isize);
                } else {
                    self.move_events(index as isize - self.events_cursor as isize);
                }
            }
            return;
        }
        if within(self.regions.plot.get(), x, y) {
            self.focus = Focus::Plot;
            if self.view == MainView::Agent {
                // A proposal clicked is `accept N` in the palette, to be run or not by Enter:
                // the row clicked, or the numbered row above it.
                let area = self.regions.plot.get();
                let scroll = self.model_scroll.0.min(self.scroll_max.page_rows.get()) as usize;
                let row = scroll + (y.saturating_sub(area.y + 1)) as usize;
                let number = {
                    let text = self.regions.page_text.borrow();
                    let from = text
                        .iter()
                        .position(|line| line.starts_with("PROPOSALS"))
                        .unwrap_or(usize::MAX);
                    (from != usize::MAX && row > from && row < text.len())
                        .then(|| {
                            text[from + 1..=row].iter().rev().find_map(|line| {
                                let rest = line.strip_prefix("  ")?;
                                let (digits, _) = rest.split_once(". ")?;
                                digits.parse::<usize>().ok()
                            })
                        })
                        .flatten()
                };
                if let Some(number) = number {
                    self.focus = Focus::Palette;
                    self.palette.set(&format!("accept {number}"));
                    self.refresh_palette();
                    self.set_status(
                        format!("accept {number}: Enter runs the proposal, Esc leaves it"),
                        StateKind::Neutral,
                    );
                }
                return;
            }
            if self.view_is_page() {
                return;
            }
            let Some(geometry) = self.regions.plot_geometry.get() else {
                return;
            };
            if !within(geometry.canvas, x, y) {
                return;
            }
            // The marker whose x is nearest the column clicked.
            let Some(spec) = self.plot_spec() else {
                return;
            };
            let window = self.window_for(&spec);
            let fraction =
                (f64::from(x - geometry.canvas.x) + 0.5) / f64::from(geometry.canvas.width);
            let target = geometry.x.0 + fraction * (geometry.x.1 - geometry.x.0);
            let nearest = views::plot::cursor_points(&spec, window)
                .into_iter()
                .enumerate()
                .filter_map(|(cursor, (series, point))| {
                    let x = spec.series.get(series)?.points.get(point)?.x;
                    x.is_finite().then_some((cursor, (x - target).abs()))
                })
                .min_by(|a, b| a.1.total_cmp(&b.1));
            if let Some((cursor, _)) = nearest {
                self.move_cursor(cursor as isize - self.plot_cursor as isize);
            }
        }
    }
}
