//! The frame: header, main column, footer, help and overlays.

use super::*;

impl App {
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
        self.regions.reset();
        self.render_header(frame, frame_layout.header);
        self.render_palette(frame, frame_layout.palette, suggestion_rows);
        // In one column a strip names the panels, the one shown marked: Tab's ring, seen.
        let mut body_area = frame_layout.body;
        if area.width < layout::NARROW_BELOW && body_area.height > 6 {
            let [tabs, rest] =
                Layout::vertical([Constraint::Length(1), Constraint::Min(3)]).areas(body_area);
            body_area = rest;
            self.render_tabs(frame, tabs);
        }
        let body = layout::body(body_area, self.focus.column(), self.navigator_width());
        if let Some(navigator) = body.navigator {
            self.regions.runs.set(navigator);
            views::runs::render(frame, navigator, self);
        }
        if let Some(main) = body.main {
            self.render_main(frame, main);
        }
        if let Some(inspector) = body.inspector {
            self.regions.details.set(inspector);
            if self.view == MainView::Monitor
                && self.selected_entry().and_then(|e| e.progress()).is_some()
            {
                let block = views::panel_fit(
                    "inspector",
                    self.selected_entry().map(|e| e.name()),
                    self.focus == Focus::Details,
                    &self.theme,
                    inspector.width,
                );
                let mut lines = views::wrap_lines(
                    views::monitor::inspector_lines(self),
                    inspector.width.saturating_sub(2) as usize,
                );
                *self.regions.details_text.borrow_mut() = views::text_of(&lines);
                views::mark_matches(
                    &mut lines,
                    self.search_mark(SearchTarget::Details),
                    &self.theme,
                );
                let max_scroll = lines
                    .len()
                    .saturating_sub(inspector.height.saturating_sub(2) as usize)
                    as u16;
                self.scroll_max.details.set(max_scroll);
                let scroll = self.details_scroll.min(max_scroll);
                let paragraph = Paragraph::new(lines).block(block).scroll((scroll, 0));
                frame.render_widget(paragraph, inspector);
                views::scrollbar(
                    frame,
                    inspector,
                    max_scroll as usize,
                    scroll as usize,
                    &self.theme,
                );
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
            let max = self.render_overlay(frame, frame_layout.body, &title, lines, *scroll);
            self.scroll_max.report.set(max);
        }
        if !self.theme.glyphs {
            views::sweep_ascii(frame.buffer_mut());
        }
        self.dirty = false;
    }

    /// The columns the run list needs to show its longest name whole.
    fn navigator_width(&self) -> u16 {
        // A run's name after its number and glyph; under it its state, what the list counts
        // against it and its kind.
        let longest = self
            .opened
            .iter()
            .map(|entry| {
                let name = views::display_width(&entry.name()) + 4;
                let state = 6
                    + entry.status_word().chars().count()
                    + 3
                    + entry.kind_word().chars().count()
                    + match (entry.warnings_count(), entry.failures_count()) {
                        (0, 0) => 0,
                        (_, 0) | (0, _) => 10,
                        _ => 19,
                    };
                name.max(state)
            })
            .max()
            .unwrap_or(0);
        // Borders and the selection mark.
        (longest + 4).min(u16::MAX as usize) as u16
    }

    /// The panel strip of a one-column screen.
    fn render_tabs(&self, frame: &mut Frame, area: Rect) {
        let theme = &self.theme;
        let mut spans = vec![Span::raw(" ")];
        let mut column = area.x + 1;
        let mut tabs = self.regions.tabs.borrow_mut();
        for focus in [Focus::Runs, Focus::Plot, Focus::Events, Focus::Details] {
            let word = match focus {
                Focus::Plot if self.view_is_page() => "page",
                Focus::Plot => "plot",
                Focus::Events if self.view_is_page() => continue,
                Focus::Events => "table",
                other => other.word(),
            };
            // With the palette focused the runs are what the column shows.
            let here =
                self.focus == focus || (self.focus == Focus::Palette && focus == Focus::Runs);
            let text = if here {
                format!("[{word}]")
            } else {
                format!(" {word} ")
            };
            let width = text.chars().count() as u16;
            tabs.push((column, column + width, focus));
            column += width + 1;
            spans.push(Span::styled(
                text,
                if here {
                    theme.accent().add_modifier(Modifier::BOLD)
                } else {
                    theme.dim()
                },
            ));
            spans.push(Span::raw(" "));
        }
        self.regions.tabs_y.set(Some(area.y));
        spans.push(Span::styled(
            format!("{} Tab moves", theme.glyph("·", "-")),
            theme.dim(),
        ));
        frame.render_widget(Paragraph::new(Line::from(spans)), area);
    }

    pub(super) fn render_main(&self, frame: &mut Frame, area: Rect) {
        if self.view == MainView::Monitor {
            views::monitor::render(frame, area, self);
            return;
        }
        if let MainView::Model(view) = self.view {
            self.regions.plot.set(area);
            views::model::render(frame, area, self, view);
            return;
        }
        if self.view == MainView::Request {
            self.regions.plot.set(area);
            views::request::render(frame, area, self);
            return;
        }
        if self.view == MainView::Agent {
            self.regions.plot.set(area);
            views::agent::render(frame, area, self);
            return;
        }
        if self.view == MainView::Result {
            self.regions.plot.set(area);
            views::stage::render(frame, area, self);
            return;
        }
        // A document's figure has no records under it: the plot has the whole column.
        let (plot_area, strip) = if self.view == MainView::Document {
            (area, Rect::default())
        } else {
            layout::main_split(area)
        };
        self.regions.plot.set(plot_area);
        self.regions.strip.set(strip);
        // A comparison's estimates are one row per parameter: the rows carry their names.
        let y_names: Vec<String> = match self.view {
            MainView::Compare(CompareView::Estimates) => views::compare::rows(self)
                .2
                .into_iter()
                .map(|row| row.label)
                .collect(),
            _ => Vec::new(),
        };
        match self.plot_spec() {
            Some(spec) => self.regions.plot_geometry.set(
                views::plot::render_named(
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
                    &y_names,
                )
                .map(|(canvas, x)| PlotGeometry { canvas, x }),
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
        if strip.height == 0 {
            // No strip under a document's figure.
        } else if self.strip_is_comparison() {
            views::compare::render(frame, strip, self);
        } else if self.strip_is_records() {
            views::records::render(frame, strip, self);
        } else {
            views::events::render(frame, strip, self);
        }
    }

    pub(super) fn render_header(&self, frame: &mut Frame, area: Rect) {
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
            Some(_) if pair.is_some() => {
                let rest = format!(" {dot} {}", self.view.word());
                let room = (area.width as usize)
                    .saturating_sub(14 + self.version.len() + 2 + 13 + rest.chars().count());
                format!(
                    "comparison {dot} {}{rest}",
                    views::clip_middle(&pair.unwrap_or_default(), room.max(12), theme)
                )
            }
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
                // The view is always shown: a long name gives way first, keeping both its ends.
                let rest = format!(
                    " {dot} {} {dot} {}{changed}{subject} {dot} {}",
                    entry.kind_word(),
                    entry.status_word(),
                    self.view.word()
                );
                let room = (area.width as usize)
                    .saturating_sub(14 + self.version.len() + 2 + rest.chars().count());
                format!(
                    "{}{rest}",
                    views::clip_middle(&entry.name(), room.max(12), theme)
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

    /// The status in lines of the terminal's width, when it does not fit beside the shortest
    /// key hint: a status is never cut, and three lines hold the longest the workspace says.
    /// Empty when it fits on the footer's one line.
    pub(super) fn status_lines(&self, width: usize) -> Vec<String> {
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

    pub(super) fn render_footer(&self, frame: &mut Frame, area: Rect) {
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
        // Each hint shown whole is a place to click: the same thing its key does.
        self.regions.footer_y.set(area.y);
        let mut column = area.x + 1;
        let mut hints = self.regions.hints.borrow_mut();
        for (part, hint) in keys.split(['│', '|']).zip([
            Hint::Quit,
            Hint::Help,
            Hint::Palette,
            Hint::NextPanel,
            Hint::Back,
            Hint::NextView,
            Hint::Back,
        ]) {
            let width = part.chars().count() as u16;
            let text = part.trim();
            let known = match hint {
                Hint::Quit => text == "q quit",
                Hint::Help => text == "? help",
                Hint::Palette => text == "Ctrl+P palette",
                Hint::NextPanel => text == "Tab panel",
                Hint::NextView => text == "v view",
                Hint::Back => text == "Esc back",
            };
            if known {
                hints.push((column, column + width, hint));
            }
            column += width + 1;
        }
        drop(hints);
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
            key(format!("1 {} {SUGGESTION_ROWS}", g("…", "to")), "palette, its list shown and nothing typed: fill that row's command"),
            key(format!("{} {} j k", g("↑", "up"), g("↓", "down")), "move in a list, scroll the details or this help"),
            key("Esc".into(), "every subject while one is selected, else the palette (in the palette: clear, then leave)"),
            key("/".into(), "search the focused panel (rows or text); in the runs, filter them"),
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
            key("} / {".into(), "next / previous panel of a figure of several (any panel; `panel N`)"),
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
            Line::from(Span::styled("Search, paging, the mouse and the palette's line", theme.title())),
            key("/".into(), "its rows (events, records, comparison) or its text (details, a model, request or result page, this help)"),
            key("  in a search".into(), "type the text; Enter or down: next match, up: previous, Esc: close where it is"),
            key("PgUp PgDn".into(), "a page of the focused panel, by its own height"),
            key("Home End  g G".into(), "the first and the last row or line"),
            key("mouse".into(), "click: focus a panel and select the run, row, plot marker, suggestion or footer key under it; wheel: scroll what is under the pointer. `mouse off` (or --no-mouse) leaves it to the terminal; while on, the terminal's own selection needs its modifier (often Shift; Option on macOS)"),
            key("@".into(), "the palette with `@` typed: a question for the configured agent (--agent CMD); its proposals run only by `accept N`, which a click on one fills"),
            key("palette editing".into(), "up with nothing typed: the commands run before, older each press; Ctrl+A Ctrl+E: line start and end; Ctrl+U: delete to the start; Ctrl+W: delete a word; Ctrl or Alt with left and right: by word"),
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

    pub(super) fn render_help(&self, frame: &mut Frame, area: Rect) {
        let width = area.width.saturating_sub(2).clamp(1, 110);
        let mut lines = self.help_lines(width.saturating_sub(2) as usize);
        *self.regions.help_text.borrow_mut() = views::text_of(&lines);
        views::mark_matches(
            &mut lines,
            self.search_mark(SearchTarget::Help),
            &self.theme,
        );
        let visible = area.height.saturating_sub(4) as usize;
        let last = lines.len().saturating_sub(visible);
        self.scroll_max.help.set(last as u16);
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
    pub(super) fn render_overlay(
        &self,
        frame: &mut Frame,
        area: Rect,
        title: &str,
        lines: Vec<Line>,
        scroll: u16,
    ) -> u16 {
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
        self.regions.overlay.set(popup);
        views::scrollbar(frame, popup, max_scroll as usize, scroll as usize, theme);
        max_scroll
    }
}
