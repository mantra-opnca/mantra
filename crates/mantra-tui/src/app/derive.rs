//! What the views draw: records, endpoints, predictions and figures derived from the selection.

use super::*;

impl App {
    /// The rows of the strip and the subject of each, for the cursor and Enter.
    pub(super) fn strip_subjects(&self) -> Vec<String> {
        if self.strip_is_comparison() {
            views::compare::rows(self)
                .2
                .into_iter()
                .map(|r| r.subject.unwrap_or_default())
                .collect()
        } else if self.strip_is_records() {
            views::records::keys(self)
                .into_iter()
                .map(|(subject, _)| subject.to_string())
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
        let k = self.endpoint_filter();
        let endpoints = self.endpoints();
        events
            .records
            .iter()
            .filter(|r| self.subject.as_ref().is_none_or(|s| &r.subject.0 == s))
            .filter(|r| follows_endpoint(r, k, &endpoints))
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
    pub(super) fn endpoint_filter(&self) -> Option<usize> {
        let name = self.endpoint.as_ref()?;
        self.endpoints().iter().position(|(n, _)| n == name)
    }

    /// Whether every endpoint declares one and the same unit, so that they may share an axis.
    pub(super) fn endpoints_share_a_unit(&self) -> bool {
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

    /// A diagnostics report with only the records of endpoint `k` (every record for `None`).
    pub(super) fn endpoint_diagnostics<'d>(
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
    pub(super) fn label_endpoint_axis(&self, figure: &mut Figure, k: Option<usize>) {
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
    pub(super) fn overlay_events(
        &self,
        events: &mantra_api::data::CanonicalEventDocument,
    ) -> mantra_api::data::CanonicalEventDocument {
        let k = self.overlay_endpoint();
        let endpoints = self.endpoints();
        let mut out = events.clone();
        out.records.retain(|r| follows_endpoint(r, k, &endpoints));
        out
    }

    /// The population predictions the selected artifact's diagnostics report carries, by
    /// subject and source row. The fit result has none of its own.
    pub(super) fn population_predictions(&self) -> HashMap<(String, u64), f64> {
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
    pub(super) fn subject_predictions(&self) -> Vec<plot::fit::SubjectPredictions> {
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
    /// Built once for a selection and kept until the selection or what it reads moves: the
    /// frame, the cursor and the strip all ask for it on one key.
    pub fn plot_spec(&self) -> Option<PlotSpec> {
        let key = format!(
            "{:?}",
            (
                self.epoch(),
                self.selected,
                self.view,
                &self.subject,
                self.replicate,
                &self.endpoint,
                self.residual,
                self.residual_axis,
                self.trace_curves,
                self.labels,
                self.theme.glyphs,
                (
                    self.comparison.as_ref().map(|c| c.candidate),
                    self.panel,
                    self.check_view,
                    self.gof,
                ),
            )
        );
        if let Some((held, spec)) = self.plot_cache.borrow().as_ref() {
            if *held == key {
                return spec.clone();
            }
        }
        let spec = self.plot_figure().map(|f| {
            let f = match self.labeller() {
                Some(labeller) => labeller.display(&f).0,
                None => f,
            };
            // A figure of several panels is drawn one at a time: the terminal's flat view is
            // a panel's, and the title says which and of how many.
            let panels = f.panels();
            let shown = self.panel.min(panels.len().saturating_sub(1));
            match panels.get(shown) {
                Some(key) if panels.len() > 1 => {
                    let mut spec = f.flatten(key);
                    // The flat view's title names the panel; its place comes first, where a
                    // long title cut at the panel's edge still shows it.
                    spec.title = format!(
                        "{}/{} {} {}",
                        shown + 1,
                        panels.len(),
                        self.theme.glyph("·", "-"),
                        spec.title
                    );
                    spec
                }
                _ => plot::flat(&f),
            }
        });
        *self.plot_cache.borrow_mut() = Some((key, spec.clone()));
        spec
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

    /// Which of a check's figures is shown: the one chosen, else its command's default.
    pub fn shown_check(&self, check: &crate::check::CheckDocument) -> usize {
        self.check_view
            .unwrap_or(check.default)
            .min(check.figures.len().saturating_sub(1))
    }

    /// One of the diagnostic figures, by the builder of its `mantra plot` command with that
    /// command's defaults, or the builder's refusal in its own words.
    pub(super) fn diagnostic_figure(
        &self,
        entry: &Opened,
        view: DiagnosticView,
    ) -> Result<Figure, String> {
        use plot::random_effects as effects;
        let report = entry
            .diagnostics()
            .ok_or("the selected artifact has no diagnostics")?;
        let endpoint = self.endpoint_filter();
        let effect_views = effects::EffectViews {
            level: effects::Level::Subject,
            layout: plot::GroupLayout::Panels,
            max_panels: 12,
            standardized: false,
        };
        match view {
            DiagnosticView::GoodnessOfFit => plot::diagnostics::goodness_of_fit(
                report,
                self.gof,
                self.endpoint.as_deref().filter(|_| endpoint.is_some()),
                false,
                None,
            ),
            DiagnosticView::ResidualHistogram => plot::diagnostics::residual_histogram(
                &self.endpoint_diagnostics(report, endpoint),
                self.residual,
                self.subject.as_deref(),
            )
            .map_err(|e| e.to_string()),
            DiagnosticView::ResidualQq => plot::diagnostics::residual_qq(
                &self.endpoint_diagnostics(report, endpoint),
                self.residual,
                self.subject.as_deref(),
            )
            .map_err(|e| e.to_string()),
            DiagnosticView::EffectDistribution => effects::eta_samples(report)
                .and_then(|samples| effects::distribution_figure(&samples, &effect_views)),
            DiagnosticView::EffectQq => effects::eta_samples(report)
                .and_then(|samples| effects::qq_figure(&samples, &effect_views)),
        }
    }

    /// The panels of the figure shown, in the figure's own order.
    pub fn figure_panels(&self) -> Vec<plot::PanelKey> {
        self.plot_figure().map(|f| f.panels()).unwrap_or_default()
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
                    &format!("Fit trace · {}", fit.minimized_name()),
                    &iterations,
                ))
            }
            MainView::Monitor => entry.progress().map(views::monitor::monitor_figure),
            MainView::Simulation => plot::simulation::simulated_observations(
                entry.simulation()?,
                self.subject.as_deref(),
                self.replicate,
                plot::simulation::SampledValue::Observations,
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
            MainView::Diagnostic(view) => self.diagnostic_figure(entry, view).ok(),
            MainView::Document => match entry.check() {
                Some(check) => check
                    .figures
                    .get(self.shown_check(check))
                    .and_then(|(_, figure)| figure.clone().ok()),
                None => entry.figure().cloned(),
            },
            MainView::Compare(view) => self.comparison_figure(view),
            MainView::Figure
            | MainView::Model(_)
            | MainView::Request
            | MainView::Agent
            | MainView::Result => None,
        }
    }

    /// The observations view over the run's output traces (`curves trace`, issue #327): the
    /// selected subject's profile with every curve the traces hold, each named by its context,
    /// built by the same builder as `mantra plot observations --curve-source trace`. Without a
    /// subject, or where the builder refuses, the observations alone with the reason.
    pub(super) fn trace_profile(&self, entry: &Opened) -> Figure {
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
    pub(super) fn time_range(&self) -> Option<(f64, f64)> {
        let spec = self.plot_spec()?;
        if spec.x.label != "Time" {
            return None;
        }
        spec.bounds().map(|(x, _)| x)
    }
}

/// Whether a record is shown under the endpoint `k` of `endpoints`: a dose, a reset or a
/// covariate always; an observation-class record when it is the endpoint's (a record naming
/// none is the only endpoint's).
fn follows_endpoint(
    record: &EventRecord,
    k: Option<usize>,
    endpoints: &[(String, Option<String>)],
) -> bool {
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
    match &record.endpoint {
        Some(id) => endpoints.get(k).is_some_and(|(n, _)| *n == id.0),
        None => k == 0 && endpoints.len() == 1,
    }
}
