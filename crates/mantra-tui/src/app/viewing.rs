//! The commands that choose what the views show.

use super::*;

impl App {
    /// The `plot` command.
    pub(super) fn cmd_plot(&mut self, argument: &str) -> Result<String, String> {
        let view = match argument {
            "" => match self.selected_entry() {
                Some(e) if e.events().is_none() && e.simulation().is_some() => MainView::Simulation,
                Some(e) if e.events().is_none() && e.diagnostics().is_some() => MainView::Residuals,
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
            "result" | "pipeline" => MainView::Result,
            "gof" | "goodness-of-fit" => MainView::Diagnostic(DiagnosticView::GoodnessOfFit),
            "histogram" | "residual-histogram" => {
                MainView::Diagnostic(DiagnosticView::ResidualHistogram)
            }
            "qq" | "residual-qq" => MainView::Diagnostic(DiagnosticView::ResidualQq),
            "random-effects" | "effects" => {
                MainView::Diagnostic(DiagnosticView::EffectDistribution)
            }
            "random-effects-qq" | "effects-qq" => MainView::Diagnostic(DiagnosticView::EffectQq),
            "document" | "check" => MainView::Document,
            other => {
                // `plot gof pred`: the prediction the observations are set against.
                if let Some(kind) = other
                    .strip_prefix("gof ")
                    .or_else(|| other.strip_prefix("goodness-of-fit "))
                {
                    let kind = kind.trim();
                    let parsed = plot::diagnostics::PredictionKind::parse(kind)
                        .filter(|k| *k != plot::diagnostics::PredictionKind::Epred)
                        .ok_or_else(|| {
                            format!(
                                "plot gof: `{kind}` is not pred, ipred or cpred (EPRED is read from a simulation of the fitted model: `mantra plot gof --simulation`)"
                            )
                        })?;
                    self.view_available(MainView::Diagnostic(DiagnosticView::GoodnessOfFit))?;
                    let before = self.gof;
                    self.gof = parsed;
                    // A kind the report does not hold is the builder's refusal, and the view
                    // stays on the kind it had.
                    if let Some(Err(reason)) = self
                        .selected_entry()
                        .map(|e| self.diagnostic_figure(e, DiagnosticView::GoodnessOfFit))
                    {
                        self.gof = before;
                        return Err(format!("plot gof: {reason}"));
                    }
                    self.view = MainView::Diagnostic(DiagnosticView::GoodnessOfFit);
                    self.focus = Focus::Plot;
                    self.panel = 0;
                    self.plot_cursor = 0;
                    self.touch();
                    return Ok(format!("plot: goodness of fit against {}", parsed.name()));
                }
                return Err(format!(
                    "plot: `{other}` is not observations, timeline, fit, simulation, residuals, gof, histogram, qq, shrinkage, random-effects, random-effects-qq, result, document, next or prev"
                ));
            }
        };
        self.view_available(view)?;
        // The record under the cursor stays the record under the cursor where the
        // new view has it.
        let record = self.current_record();
        if self.view != view {
            self.panel = 0;
        }
        self.view = view;
        self.focus = Focus::Plot;
        self.seek_record(&record);
        Ok(format!("plot: {}", view.word()))
    }

    /// The `window` command.
    pub(super) fn cmd_window(&mut self, argument: &str) -> Result<String, String> {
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

    /// The `subject` command.
    pub(super) fn cmd_subject(&mut self, argument: &str) -> Result<String, String> {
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

    /// The `endpoint` command.
    pub(super) fn cmd_endpoint(&mut self, argument: &str) -> Result<String, String> {
        let endpoints = self.endpoints();
        if endpoints.len() < 2 {
            return Err(
                "endpoint: the selected artifact's model declares one endpoint, or none is opened"
                    .into(),
            );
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

    /// The `curves` command.
    pub(super) fn cmd_curves(&mut self, argument: &str) -> Result<String, String> {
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

    /// The `labels` command.
    pub(super) fn cmd_labels(&mut self) -> Result<String, String> {
        self.labels = !self.labels;
        Ok(if self.labels {
            "display labels on: ids are shown as their symbols".into()
        } else {
            "display labels off: ids are shown exactly".into()
        })
    }

    /// The `log` command.
    pub(super) fn cmd_log(&mut self) -> Result<String, String> {
        self.log_y = !self.log_y;
        Ok(if self.log_y {
            "log y axis".into()
        } else {
            "linear y axis".into()
        })
    }

    /// The `replicate` command.
    pub(super) fn cmd_replicate(&mut self, argument: &str) -> Result<String, String> {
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

    /// The `residual` command.
    pub(super) fn cmd_residual(&mut self, argument: &str) -> Result<String, String> {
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
            Some(other) => return Err(format!("residual: `{other}` is not time or prediction")),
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

    /// The pipeline stage whose result is shown: the one chosen where the pipeline has it,
    /// else its authoritative stage, else the last stage that ran.
    pub fn shown_stage(
        &self,
        pipeline: &mantra_api::fit::pipeline::PipelineResult,
    ) -> Option<String> {
        let ran = |id: &str| crate::open::stage_of(pipeline, id).is_some();
        self.stage
            .clone()
            .filter(|id| ran(id))
            .or_else(|| pipeline.authoritative_stage.clone().filter(|id| ran(id)))
            .or_else(|| {
                pipeline
                    .stages
                    .iter()
                    .rev()
                    .map(|stage| stage.stage_id.clone())
                    .find(|id| ran(id))
            })
    }

    /// The `stage` command: a pipeline's stage by id, or the next or previous one that ran.
    /// The `panel` command: another panel of the figure shown.
    pub(super) fn cmd_panel(&mut self, argument: &str) -> Result<String, String> {
        let panels = self.figure_panels();
        if panels.len() < 2 {
            return Err("panel: the figure shown has one panel".into());
        }
        let current = self.panel.min(panels.len() - 1);
        let chosen = match argument.trim() {
            "" | "next" => (current + 1) % panels.len(),
            "prev" | "previous" => (current + panels.len() - 1) % panels.len(),
            text => match text.parse::<usize>() {
                Ok(n) if (1..=panels.len()).contains(&n) => n - 1,
                _ => {
                    return Err(format!(
                        "panel: `{text}` is not next, prev or a number from 1 to {}",
                        panels.len()
                    ))
                }
            },
        };
        self.panel = chosen;
        self.plot_cursor = 0;
        self.touch();
        Ok(format!(
            "panel {} of {}: {}",
            chosen + 1,
            panels.len(),
            panels[chosen].describe()
        ))
    }

    /// The `check` command: another figure of a predictive check's summary.
    pub(super) fn cmd_check(&mut self, argument: &str) -> Result<String, String> {
        let check = self
            .selected_entry()
            .and_then(|e| e.check())
            .ok_or("check: the selected artifact is not a predictive check's summary")?;
        let names: Vec<String> = check.figures.iter().map(|(name, _)| name.clone()).collect();
        if names.is_empty() {
            return Err(format!(
                "check: no `mantra plot` command draws a {} from its file alone",
                check.kind
            ));
        }
        let current = self.shown_check(check);
        let chosen = match argument.trim() {
            "" | "next" => (current + 1) % names.len(),
            "prev" | "previous" => (current + names.len() - 1) % names.len(),
            name => names.iter().position(|n| n == name).ok_or_else(|| {
                format!(
                    "check: this {} has no figure `{name}` (it has {})",
                    check.kind,
                    names.join(", ")
                )
            })?,
        };
        // A figure its builder refused is said so, in the builder's words, and not shown.
        if let Err(reason) = &check.figures[chosen].1 {
            return Err(format!("check {}: {reason}", names[chosen]));
        }
        let status = format!(
            "check: {} ({} of {})",
            names[chosen],
            chosen + 1,
            names.len()
        );
        self.check_view = Some(chosen);
        self.panel = 0;
        self.plot_cursor = 0;
        self.view = MainView::Document;
        self.focus = Focus::Plot;
        self.touch();
        Ok(status)
    }

    pub(super) fn cmd_stage(&mut self, argument: &str) -> Result<String, String> {
        let pipeline = self
            .selected_entry()
            .and_then(|e| e.pipeline())
            .ok_or("stage: the selected artifact is not a pipeline's result")?;
        let ran: Vec<String> = pipeline
            .stages
            .iter()
            .map(|stage| stage.stage_id.clone())
            .filter(|id| crate::open::stage_of(pipeline, id).is_some())
            .collect();
        if ran.is_empty() {
            return Err("stage: no stage of this pipeline ran, so none has a result".into());
        }
        let current = self
            .shown_stage(pipeline)
            .and_then(|id| ran.iter().position(|r| *r == id))
            .unwrap_or(0);
        let chosen = match argument.trim() {
            "" | "next" => ran[(current + 1) % ran.len()].clone(),
            "prev" => ran[(current + ran.len() - 1) % ran.len()].clone(),
            id => {
                if let Some(found) = ran.iter().find(|r| r.as_str() == id) {
                    found.clone()
                } else if let Some(stage) = pipeline.stages.iter().find(|s| s.stage_id == id) {
                    return Err(format!(
                        "stage: `{}` has no result: it {}",
                        stage.stage_id,
                        match &stage.outcome {
                            mantra_api::fit::pipeline::StageOutcome::Failed { message, .. } =>
                                format!("failed ({message})"),
                            mantra_api::fit::pipeline::StageOutcome::NotRun { reason } =>
                                format!("was not run ({reason})"),
                            mantra_api::fit::pipeline::StageOutcome::Ran { .. } =>
                                "ran".to_string(),
                        }
                    ));
                } else {
                    return Err(format!(
                        "stage: no stage `{id}`; the pipeline's stages that ran: {}",
                        ran.join(", ")
                    ));
                }
            }
        };
        let result = crate::open::stage_of(pipeline, &chosen).expect("it ran");
        let said = format!(
            "stage {chosen}: {} ({})",
            result.header.objective_name,
            views::stage::state_word(result).0
        );
        self.stage = Some(chosen);
        self.model_scroll = (0, 0);
        Ok(said)
    }
}
