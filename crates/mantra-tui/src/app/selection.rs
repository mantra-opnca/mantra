//! The selection kept by identity, the strip, the cursor and the time window.

use super::*;

impl App {
    pub(super) fn kept(&self) -> Kept {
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
    pub(super) fn current_record(&self) -> Option<(String, u64)> {
        let subject = self.strip_subjects().get(self.events_cursor).cloned()?;
        let row = self.strip_source_rows().get(self.events_cursor).copied()?;
        Some((subject, row))
    }

    /// Moves the strip and the plot cursor to `record` where the views have it, else to the
    /// first row.
    pub(super) fn seek_record(&mut self, record: &Option<(String, u64)>) {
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
    pub(super) fn default_view(&self) -> MainView {
        match self.selected_entry() {
            Some(Opened::Progress(_)) => MainView::Monitor,
            Some(Opened::Model(_)) => MainView::Model(ModelView::Listing),
            Some(Opened::FitOutput(_)) => MainView::FitTrace,
            Some(Opened::Simulation(_)) => MainView::Simulation,
            Some(Opened::Diagnostics(_)) => MainView::Residuals,
            // A registered contract read by its fields opens on its page; a check or a
            // figure file on its figure.
            Some(e) if e.check().is_some_and(|c| c.contract.is_some()) => MainView::Result,
            Some(e) if e.check().is_some() || e.figure().is_some() => MainView::Document,
            Some(Opened::Document(_)) => MainView::Result,
            Some(e) if e.pipeline().is_some() => MainView::Result,
            Some(e) if e.fit().is_none() && e.stage_result().is_some() => MainView::Result,
            Some(e) if e.events().is_none() && e.simulation().is_some() => MainView::Simulation,
            Some(e) if e.events().is_none() && e.diagnostics().is_some() => MainView::Residuals,
            _ => MainView::Observations,
        }
    }

    /// Settles the views on the selected artifact. `kept` is what they showed before: the
    /// subject, the replicate, the view and the strip's record are put back where the artifact
    /// has them, and the time window where the artifact is the same one re-read (`moved` is
    /// false). What could not be kept is returned, each with its reason, for the status line.
    pub(super) fn after_selection(&mut self, kept: Option<Kept>, moved: bool) -> Vec<String> {
        let mut notes = Vec::new();
        self.touch();
        self.events_cursor = 0;
        self.plot_cursor = 0;
        self.monitor_hold = None;
        if moved {
            self.details_scroll = 0;
        }
        self.subject = None;
        self.replicate = None;
        self.x_window = None;
        if moved {
            self.panel = 0;
            self.check_view = None;
        }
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

    pub(super) fn select_run(&mut self, delta: isize) {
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

    pub(super) fn move_events(&mut self, delta: isize) {
        let count = if self.strip_is_comparison() {
            views::compare::rows(self).2.len()
        } else if self.strip_is_records() {
            views::records::keys(self).len()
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
    pub(super) fn strip_source_rows(&self) -> Vec<u64> {
        if self.strip_is_comparison() {
            Vec::new()
        } else if self.strip_is_records() {
            views::records::keys(self)
                .into_iter()
                .map(|(_, row)| row as u64)
                .collect()
        } else {
            self.filtered_records()
                .iter()
                .map(|r| r.source_row as u64)
                .collect()
        }
    }

    pub(super) fn move_cursor(&mut self, delta: isize) {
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

    pub(super) fn window_status(&self) -> String {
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
    pub(super) fn move_window(&mut self, factor: f64, shift: f64) {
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
    pub(super) fn escape(&mut self) {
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
            MainView::Result
                if entry.is_none_or(|e| {
                    e.stage_result().is_none() && e.pipeline().is_none() && e.check().is_none()
                }) =>
            {
                Err("plot result: the selected artifact holds no stage or pipeline result and is no predictive check".into())
            }
            MainView::Document if entry.is_some_and(|e| e.check().is_some_and(|c| c.figures.is_empty())) => {
                Err("plot document: no `mantra plot` command draws this document from its file alone; `plot result` is its page".into())
            }
            MainView::Document
                if entry.is_none_or(|e| e.check().is_none() && e.figure().is_none()) =>
            {
                Err("plot document: the selected artifact is not a figure file or a predictive check's summary".into())
            }
            // A diagnostic view is available where its builder draws it: its refusal (a
            // discrete endpoint's goodness of fit, a report with no random effect) is the
            // reason shown.
            MainView::Diagnostic(kind) => match entry {
                Some(e) if e.diagnostics().is_some() => self
                    .diagnostic_figure(e, kind)
                    .map(|_| ())
                    .map_err(|reason| format!("plot {}: {reason}", view.word())),
                _ => Err(format!(
                    "plot {}: the selected artifact has no diagnostics",
                    view.word()
                )),
            },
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
}
