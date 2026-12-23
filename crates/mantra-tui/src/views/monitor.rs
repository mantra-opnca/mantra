//! The live monitor: a phase stepper, the fit trace, the progress records, and an inspector that
//! keeps execution state apart from scientific state. Fed by a progress stream; job controls
//! wait for the job layer (Stage 2) and say so.

use super::{clip, fmt_num, heading, kv, kv_styled, panel};
use crate::app::{App, Focus};
use crate::theme::{kind_of_status, StateKind};
use mantra_api::jobs::progress_event::{EventKind, ProgressEvent, Status};
use mantra_api::jobs::{JobState, ProgressTail};
use mantra_api::plot::{Figure, Geom, Scale, SeriesData, SeriesRole};
use ratatui::layout::{Constraint, Layout, Rect};
use ratatui::style::Modifier;
use ratatui::text::{Line, Span};
use ratatui::widgets::{Cell, Paragraph, Row, Table, TableState};
use ratatui::Frame;

const KEY: usize = 12;

/// The fit trace of a feed: objective and gradient norm per iteration, rejected steps marked.
pub fn trace_spec(tail: &ProgressTail) -> Figure {
    let mut spec = Figure::new(
        "fit trace",
        Scale::continuous("iteration"),
        Scale::continuous("value"),
    );
    spec.analysis = Some("fit_trace".into());
    let mut objective = SeriesData::new("objective", SeriesRole::Iteration, Geom::Line);
    let mut gradient = SeriesData::new("gradient norm", SeriesRole::Other, Geom::Line);
    let mut rejected = SeriesData::new("rejected step", SeriesRole::RejectedIteration, Geom::Point);
    for event in &tail.iterations {
        let x = event.completed.unwrap_or(0) as f64;
        let metrics = event.metrics.clone().unwrap_or_default();
        if let Some(value) = metrics.objective {
            objective.push_labeled(x, value, format!("iteration {}", x as u64));
            if event.rejection.is_some() {
                rejected.push_labeled(x, value, event.rejection.clone().unwrap_or_default());
            }
        }
        if let Some(value) = metrics.gradient_norm {
            gradient.push(x, value);
        }
    }
    for series in [objective, gradient, rejected] {
        if !series.is_empty() {
            spec.push_series(series);
        }
    }
    if tail.iterations_seen as usize > tail.iterations.len() {
        spec.notes.push(format!(
            "last {} of {} iterations kept",
            tail.iterations.len(),
            tail.iterations_seen
        ));
    }
    spec
}

/// An ended job's fit bundle, its estimates and its configuration: read once, when the job
/// is first seen ended, and kept on the entry (a re-read of the artifact reads it again).
fn ended_fit_bundle(
    progress: &crate::open::ProgressEntry,
) -> Option<&(serde_json::Value, Option<serde_json::Value>)> {
    let state = progress.job_state()?;
    if !state.is_terminal() {
        return None;
    }
    progress
        .ended_result
        .get_or_init(|| {
            let (_, files) = progress.job.as_ref()?;
            let request = files.request.as_ref()?;
            let mantra_api::jobs::JobResult::Bundle { path } = &request.result else {
                return None;
            };
            let path = std::path::Path::new(path);
            let read = |name: &str| -> Option<serde_json::Value> {
                serde_json::from_slice(&std::fs::read(path.join(name)).ok()?).ok()
            };
            let estimates = read("estimates.json")?;
            estimates.get("converged")?.as_bool()?;
            Some((estimates, read("configuration.json")))
        })
        .as_ref()
}

/// The monitor's trace: the ended fit's own iterations where its result holds more than the
/// feed sampled, the feed's otherwise. The figure drawn and the one the cursor walks.
pub fn monitor_figure(progress: &crate::open::ProgressEntry) -> Figure {
    ended_fit_bundle(progress)
        .and_then(|(e, _)| result_trace_spec(e, progress.tail.iterations_seen as usize))
        .unwrap_or_else(|| trace_spec(&progress.tail))
}

/// The fit's own trace, from its result: every iteration, where the feed holds a sample.
/// The feed reports the latest iteration at its interval, so a short fit may report none.
fn result_trace_spec(estimates: &serde_json::Value, sampled: usize) -> Option<Figure> {
    let iterations = estimates.get("iterations")?.as_array()?;
    if iterations.len() <= sampled {
        return None;
    }
    let mut spec = Figure::new(
        "fit trace",
        Scale::continuous("iteration"),
        Scale::continuous("value"),
    );
    spec.analysis = Some("fit_trace".into());
    let mut objective = SeriesData::new("objective", SeriesRole::Iteration, Geom::Line);
    let mut gradient = SeriesData::new("gradient norm", SeriesRole::Other, Geom::Line);
    for (i, record) in iterations.iter().enumerate() {
        let x = record
            .get("iteration")
            .and_then(|v| v.as_u64())
            .unwrap_or(i as u64) as f64;
        if let Some(value) = record.get("objective").and_then(|v| v.as_f64()) {
            objective.push_labeled(x, value, format!("iteration {}", x as u64));
        }
        if let Some(value) = record.get("gradient_norm").and_then(|v| v.as_f64()) {
            gradient.push(x, value);
        }
    }
    for series in [objective, gradient] {
        if !series.is_empty() {
            spec.push_series(series);
        }
    }
    spec.notes.push(format!(
        "from the result: {} iteration(s); the live feed sampled {sampled}",
        iterations.len()
    ));
    Some(spec)
}

fn stepper(app: &App, tail: &ProgressTail) -> Line<'static> {
    let theme = &app.theme;
    let mut spans: Vec<Span<'static>> = Vec::new();
    let running = tail.outcome.is_none();
    for (i, phase) in tail.phases.iter().enumerate() {
        if i > 0 {
            spans.push(Span::styled(" ── ", theme.dim()));
        }
        let (kind, glyph) = match phase.completed_ms {
            Some(_) => (StateKind::Ok, theme.state_glyph(StateKind::Ok)),
            None if running => (StateKind::Running, theme.glyph("●", "*")),
            None => (StateKind::Warn, theme.state_glyph(StateKind::Warn)),
        };
        spans.push(Span::styled(
            format!("{glyph} {}", phase.name.to_uppercase()),
            theme.state(kind),
        ));
    }
    if running {
        spans.push(Span::styled(" ── ", theme.dim()));
        spans.push(Span::styled(
            format!("{} …", theme.glyph("○", "o")),
            theme.dim(),
        ));
    }
    if spans.is_empty() {
        spans.push(Span::styled("no phase reported yet", theme.dim()));
    }
    Line::from(spans)
}

/// A population search's event in words (issue #417).
fn search_line(event: &ProgressEvent) -> String {
    let search = event.search.clone().unwrap_or_default();
    match event.event {
        EventKind::SearchStopped => format!(
            "run {} stopped: {}",
            search.restart.unwrap_or(0) + 1,
            event.message.clone().unwrap_or_default()
        ),
        EventKind::PolishStarted => format!(
            "polish {} of {}",
            search.polish.unwrap_or(0),
            search.polishes.unwrap_or(0)
        ),
        _ => format!(
            "run {} generation {} best {} best ever {} ({} finite, {} failed)",
            search.restart.unwrap_or(0) + 1,
            search.generation.unwrap_or(0),
            search.best.map(fmt_num).unwrap_or_else(|| "—".into()),
            search.best_ever.map(fmt_num).unwrap_or_else(|| "—".into()),
            search.finite.unwrap_or(0),
            search.failed.unwrap_or(0)
        ),
    }
}

fn record_row<'a>(app: &App, event: &ProgressEvent) -> Row<'a> {
    let theme = &app.theme;
    let kind_word = match event.event {
        EventKind::RunStarted => "run started",
        EventKind::PhaseStarted => "phase started",
        EventKind::PhaseCompleted => "phase completed",
        EventKind::Progress => "progress",
        EventKind::FitIteration => {
            if event.rejection.is_some() {
                "step rejected"
            } else {
                "step accepted"
            }
        }
        EventKind::WarningSummary => "warnings",
        EventKind::ArtifactWritten => "artifact",
        EventKind::RunCompleted => "run completed",
        EventKind::RunPartial => "run partial",
        EventKind::RunFailed => "run failed",
        EventKind::SearchGeneration => "generation",
        EventKind::SearchStopped => "search stopped",
        EventKind::PolishStarted => "polish started",
        EventKind::StageStarted => "stage",
    };
    let kind = match event.event {
        EventKind::FitIteration if event.rejection.is_some() => StateKind::Warn,
        EventKind::RunFailed => StateKind::Fail,
        EventKind::RunPartial | EventKind::WarningSummary => StateKind::Warn,
        EventKind::RunCompleted | EventKind::PhaseCompleted => StateKind::Ok,
        _ => StateKind::Neutral,
    };
    let details = match event.event {
        EventKind::FitIteration => {
            let m = event.metrics.clone().unwrap_or_default();
            let mut text = format!(
                "obj {} grad {} step {}",
                m.objective.map(fmt_num).unwrap_or_else(|| "—".into()),
                m.gradient_norm.map(fmt_num).unwrap_or_else(|| "—".into()),
                m.step.map(fmt_num).unwrap_or_else(|| "—".into())
            );
            if let Some(rejection) = &event.rejection {
                text = format!("{rejection}: {text}");
            }
            text
        }
        EventKind::Progress => format!(
            "{} {}{}",
            event.completed.unwrap_or(0),
            event.unit.clone().unwrap_or_default(),
            event.total.map(|t| format!(" of {t}")).unwrap_or_default()
        ),
        EventKind::SearchGeneration | EventKind::SearchStopped | EventKind::PolishStarted => {
            search_line(event)
        }
        EventKind::StageStarted => event.stage.clone().unwrap_or_default(),
        _ => event
            .message
            .clone()
            .or_else(|| event.phase.clone())
            .or_else(|| event.path.clone())
            .unwrap_or_default(),
    };
    Row::new(vec![
        Cell::from(Span::styled(event.sequence.to_string(), theme.dim())),
        Cell::from(format!("{:.1}s", event.elapsed_ms as f64 / 1000.0)),
        Cell::from(
            event
                .completed
                .map(|c| c.to_string())
                .unwrap_or_else(|| "—".into()),
        ),
        Cell::from(Span::styled(kind_word, theme.state(kind))),
        Cell::from(clip(&details, 60)),
    ])
}

pub fn render(frame: &mut Frame, area: Rect, app: &App) {
    let theme = &app.theme;
    let Some(progress) = app.selected_entry().and_then(|e| e.progress()) else {
        let block = panel("monitor", None, app.focus == Focus::Plot, theme);
        frame.render_widget(
            Paragraph::new(Span::styled(
                "select a progress stream or a job to monitor it",
                theme.dim(),
            ))
            .block(block),
            area,
        );
        return;
    };
    let tail = &progress.tail;
    let [stepper_area, plot_area, records_area] = Layout::vertical([
        Constraint::Length(3),
        Constraint::Min(6),
        Constraint::Length(9),
    ])
    .areas(area);
    let context = Some(format!(
        "{} {} {:.1}s",
        tail.command.clone().unwrap_or_default(),
        theme.glyph("·", "-"),
        tail.elapsed_ms() as f64 / 1000.0
    ));
    frame.render_widget(
        Paragraph::new(stepper(app, tail)).block(panel("phases", context, false, theme)),
        stepper_area,
    );
    let bundle = ended_fit_bundle(progress);
    let result_iterations =
        bundle.and_then(|(e, _)| e.get("iterations").and_then(|i| i.as_array()).map(Vec::len));
    let figure = monitor_figure(progress);
    let spec = mantra_api::plot::flat(&figure);
    app.regions.plot.set(plot_area);
    let geometry = super::plot::render(
        frame,
        plot_area,
        &spec,
        super::plot::PlotOptions {
            log_y: app.log_y,
            cursor: app.plot_cursor_for(&spec),
            normalize_per_series: true,
            focused: app.focus == Focus::Plot,
            x_window: None,
        },
        theme,
    );
    app.regions
        .plot_geometry
        .set(geometry.map(|(canvas, x)| crate::app::PlotGeometry { canvas, x }));
    let records: Vec<&ProgressEvent> = tail.iterations.iter().collect();
    let shown = records
        .len()
        .min(records_area.height.saturating_sub(3) as usize);
    // Following, the strip shows the tail with the last record selected. Holding, it shows
    // the held record where it was, by its sequence number: records that arrive lengthen the
    // list below and move nothing on screen.
    let held = app
        .monitor_hold
        .and_then(|sequence| records.iter().position(|e| e.sequence == sequence));
    let (start, selected) = match held {
        Some(index) => {
            let start = index.saturating_sub(shown / 2).min(records.len() - shown);
            (start, Some(index - start))
        }
        None => (records.len() - shown, shown.checked_sub(1)),
    };
    let rows: Vec<Row> = records[start..start + shown]
        .iter()
        .map(|e| record_row(app, e))
        .collect();
    let context = match held {
        Some(_) => format!(
            "held {} {} new {} End follows",
            theme.glyph("·", "-"),
            app.monitor_unseen(),
            theme.glyph("·", "-"),
        ),
        // The feed samples the latest iteration at its interval: say what it sampled.
        None => match result_iterations {
            Some(total) => format!(
                "{} of {total} iterations sampled by the feed",
                tail.iterations_seen
            ),
            None => format!("{} iterations sampled", tail.iterations_seen),
        },
    };
    let table = Table::new(
        rows,
        [
            Constraint::Length(5),
            Constraint::Length(8),
            Constraint::Length(6),
            Constraint::Length(15),
            Constraint::Min(10),
        ],
    )
    .header(Row::new(vec!["#", "time", "iter", "event", "details"]).style(theme.dim()))
    .block(panel(
        "progress records",
        Some(context),
        app.focus == Focus::Events,
        theme,
    ))
    .row_highlight_style(theme.accent().add_modifier(Modifier::REVERSED));
    app.regions.strip.set(records_area);
    app.regions.strip_rows.set(crate::app::RowSpan {
        y: records_area.y + 2,
        first: start,
        count: shown,
    });
    let mut state = TableState::default().with_selected(selected);
    frame.render_stateful_widget(table, records_area, &mut state);
}

/// An ended job's stage result (`stage-result.json`), read once: a stage that is not a fit's
/// estimates ends in the word its own law allows.
fn ended_stage(
    progress: &crate::open::ProgressEntry,
) -> Option<&mantra_api::fit::stage::StageResult> {
    if !progress.job_state()?.is_terminal() {
        return None;
    }
    progress
        .ended_stage
        .get_or_init(|| {
            let (_, files) = progress.job.as_ref()?;
            let mantra_api::jobs::JobResult::Bundle { path } = &files.request.as_ref()?.result
            else {
                return None;
            };
            let bytes = std::fs::read(std::path::Path::new(path).join("stage-result.json")).ok()?;
            serde_json::from_slice(&bytes).ok().map(Box::new)
        })
        .as_deref()
}

fn stage_outcome(app: &App, progress: &crate::open::ProgressEntry) -> Option<Vec<Line<'static>>> {
    let theme = &app.theme;
    let stage = ended_stage(progress)?;
    let (word, state) = super::stage::state_word(stage);
    Some(vec![
        kv("objective", stage.header.objective_name.clone(), KEY, theme),
        kv(
            "stage",
            super::stage::kind_word(stage.payload.kind()).to_string(),
            KEY,
            theme,
        ),
        kv_styled("state", theme.state_span(state, &word), KEY, theme),
        Line::from(Span::styled("`result` opens it", theme.dim())),
    ])
}

/// An ended job's fit, read from the bundle it wrote: whether it converged, after how many
/// iterations of its budget, and its objective; a fit stopped by its budget says how to raise
/// it. `None` while the job runs or where its result is not a fit bundle.
fn fit_outcome(app: &App, progress: &crate::open::ProgressEntry) -> Option<Vec<Line<'static>>> {
    let theme = &app.theme;
    let (estimates, configuration) = ended_fit_bundle(progress)?;
    let converged = estimates.get("converged")?.as_bool()?;
    let iterations = estimates
        .get("iterations")
        .and_then(|i| i.as_array())
        .map_or(0, Vec::len);
    let budget = configuration
        .as_ref()
        .and_then(|c| c.get("max_iterations").and_then(|m| m.as_u64()));
    let word = if converged {
        "converged"
    } else {
        "not converged"
    };
    let mut lines = vec![kv_styled(
        "fit",
        theme.state_span(
            if converged {
                StateKind::Ok
            } else {
                StateKind::Warn
            },
            &format!(
                "{word} after {iterations} iteration(s){}",
                budget
                    .map(|b| format!(" of a budget of {b}"))
                    .unwrap_or_default()
            ),
        ),
        KEY,
        theme,
    )];
    lines.push(kv(
        "objective",
        estimates
            .get("objective")
            .and_then(|o| o.as_f64())
            .map(fmt_num)
            .unwrap_or_else(|| "—".into()),
        KEY,
        theme,
    ));
    if !converged && budget.is_some_and(|b| iterations as u64 >= b) {
        lines.push(Line::from(Span::styled(
            "it stopped at its iteration budget, not at a minimum: `request`, `set --max-iterations N`, then `submit again`",
            theme.state(StateKind::Warn),
        )));
    }
    lines.push(Line::from(Span::styled("`result` opens it", theme.dim())));
    Some(lines)
}

pub fn inspector_lines(app: &App) -> Vec<Line<'static>> {
    let theme = &app.theme;
    let Some(progress) = app.selected_entry().and_then(|e| e.progress()) else {
        return Vec::new();
    };
    let tail = &progress.tail;
    let mut out = Vec::new();
    out.push(heading("Execution state", theme));
    let state_word = progress
        .job_state()
        .map(|s| s.word().to_string())
        .unwrap_or_else(|| match tail.status() {
            Status::Running => "running".into(),
            Status::Completed => "completed".into(),
            Status::Partial => "partial".into(),
            Status::Failed => "failed".into(),
        });
    out.push(kv_styled(
        "state",
        theme.state_span(kind_of_status(&state_word), &state_word),
        KEY,
        theme,
    ));
    if let Some(last) = tail.iterations.back() {
        out.push(kv(
            "iteration",
            format!(
                "{}{}",
                last.completed.unwrap_or(0),
                last.total
                    .map(|t| format!(" of at most {t}"))
                    .unwrap_or_default()
            ),
            KEY,
            theme,
        ));
    }
    out.push(kv(
        "elapsed",
        format!("{:.1}s", tail.elapsed_ms() as f64 / 1000.0),
        KEY,
        theme,
    ));
    if let Some(phase) = tail.current_phase() {
        out.push(kv("phase", phase.name.clone(), KEY, theme));
    }
    if let Some(stage) = &tail.latest_stage {
        out.push(kv("stage", stage.clone(), KEY, theme));
    }
    if let Some(search) = &tail.latest_search {
        out.push(kv("search", search_line(search), KEY, theme));
    }
    if let Some(count) = &tail.latest_count {
        out.push(kv(
            "tasks",
            format!(
                "{} {}{}",
                count.completed.unwrap_or(0),
                count.unit.clone().unwrap_or_default(),
                count.total.map(|t| format!(" of {t}")).unwrap_or_default()
            ),
            KEY,
            theme,
        ));
    }
    out.push(heading("Scientific state", theme));
    // An ended fit's result says how it ended: read from the bundle it wrote.
    if let Some(summary) = fit_outcome(app, progress).or_else(|| stage_outcome(app, progress)) {
        out.extend(summary);
    } else {
        match tail.iterations.back().and_then(|e| e.metrics.clone()) {
            Some(m) => {
                let word = if tail.outcome.is_some() {
                    "see result"
                } else {
                    "not yet converged"
                };
                out.push(kv_styled(
                    "status",
                    theme.state_span(StateKind::Warn, word),
                    KEY,
                    theme,
                ));
                out.push(kv(
                    "objective",
                    m.objective.map(fmt_num).unwrap_or_else(|| "—".into()),
                    KEY,
                    theme,
                ));
                out.push(kv(
                    "gradient",
                    m.gradient_norm.map(fmt_num).unwrap_or_else(|| "—".into()),
                    KEY,
                    theme,
                ));
                let last = tail.iterations.back().and_then(|e| e.rejection.clone());
                out.push(kv(
                    "last step",
                    last.map(|r| format!("rejected ({r})"))
                        .unwrap_or_else(|| "accepted".into()),
                    KEY,
                    theme,
                ));
            }
            None => out.push(Line::from(Span::styled(
                "no iteration reported yet; the result says whether the fit converged",
                theme.dim(),
            ))),
        }
    }
    out.push(heading("Artifacts", theme));
    if tail.artifacts.is_empty() {
        out.push(kv_styled(
            "result",
            theme.state_span(StateKind::Warn, "pending"),
            KEY,
            theme,
        ));
    } else {
        for artifact in &tail.artifacts {
            out.push(Line::from(format!("  {artifact}")));
        }
    }
    if !tail.warnings.is_empty() {
        out.push(heading(
            &format!("Warnings ({})", tail.warnings.len()),
            theme,
        ));
        for warning in &tail.warnings {
            for text in warning.representatives.clone().unwrap_or_default() {
                out.push(Line::from(Span::styled(
                    format!("△ {text}"),
                    theme.state(StateKind::Warn),
                )));
            }
        }
    }
    out.push(heading("Job controls", theme));
    match &progress.job {
        Some((dir, files)) => {
            out.push(kv("job", dir.display().to_string(), KEY, theme));
            if let Some(supervisor) = &files.supervisor {
                out.push(kv(
                    "supervisor",
                    format!(
                        "pid {} on {}{}",
                        supervisor.supervisor_pid,
                        supervisor.hostname,
                        // Once the exit record is written the job has ended, whatever a pid
                        // check says now (the number may be another process's by then).
                        match (files.exit.is_some(), files.supervisor_alive) {
                            (true, _) => " (ended: its exit record is written)",
                            (false, Some(true)) => " (alive)",
                            (false, Some(false)) => " (gone, with no exit record)",
                            (false, None) => " (not on this host)",
                        }
                    ),
                    KEY,
                    theme,
                ));
                out.push(kv(
                    "command pid",
                    supervisor.child_pid.to_string(),
                    KEY,
                    theme,
                ));
            }
            if let Some(remote) = &files.remote {
                out.push(heading("At another site", theme));
                out.push(kv("site", remote.site.clone(), KEY, theme));
                out.push(kv("profile", remote.profile.clone(), KEY, theme));
                let submission = serde_json::to_value(remote.submission)
                    .ok()
                    .and_then(|v| v.as_str().map(str::to_string))
                    .unwrap_or_default();
                out.push(kv_styled(
                    "submission",
                    theme.state_span(
                        match remote.submission {
                            mantra_api::jobs::SubmissionOutcome::Acknowledged => StateKind::Ok,
                            mantra_api::jobs::SubmissionOutcome::Uncertain
                            | mantra_api::jobs::SubmissionOutcome::NotAccepted => StateKind::Warn,
                            mantra_api::jobs::SubmissionOutcome::Refused => StateKind::Fail,
                        },
                        &submission,
                    ),
                    KEY,
                    theme,
                ));
                if let Some(id) = &remote.manager_job_id {
                    out.push(kv(&remote.manager, id.clone(), KEY, theme));
                }
                match &files.remote_status {
                    Some(seen) => {
                        out.push(kv(
                            "site says",
                            format!("{} (`{}`)", seen.state.word(), seen.raw),
                            KEY,
                            theme,
                        ));
                        out.push(kv("as of", seen.observed_at.clone(), KEY, theme));
                    }
                    None => out.push(kv("site says", "not asked yet", KEY, theme)),
                }
                if let Some(detail) = remote.detail.as_ref().or(remote.reconciled.as_ref()) {
                    out.push(kv("detail", detail.clone(), KEY, theme));
                }
                out.push(Line::from(Span::styled(
                    "sync brings it up to date · retrieve copies the ended job's result",
                    theme.accent(),
                )));
            }
            if let Some(request) = &files.request {
                out.push(kv("result", request.result.path(), KEY, theme));
                out.push(kv(
                    "submitted by",
                    format!(
                        "{} pid {} on {}",
                        request.submitted_by.frontend,
                        request.submitted_by.pid,
                        request.submitted_by.hostname
                    ),
                    KEY,
                    theme,
                ));
            }
            match &progress.registration {
                Some(Ok(id)) => out.push(kv("attempt", format!("{id} (recorded)"), KEY, theme)),
                Some(Err(reason)) => out.push(kv_styled(
                    "attempt",
                    theme.state_span(StateKind::Fail, &format!("not recorded: {reason}")),
                    KEY,
                    theme,
                )),
                None => {}
            }
            if files.cancel_requested {
                out.push(kv_styled(
                    "cancel",
                    theme.state_span(StateKind::Warn, "requested"),
                    KEY,
                    theme,
                ));
            }
            for (name, error) in &files.unreadable {
                out.push(Line::from(Span::styled(
                    format!("  {name}: {error}"),
                    theme.state(StateKind::Fail),
                )));
            }
            let cancel = match app.availability("cancel") {
                crate::command::Availability::Available => "c cancel".to_string(),
                crate::command::Availability::Unavailable(reason) => {
                    format!("cancel unavailable: {reason}")
                }
            };
            let detach = match progress.job_state() {
                Some(JobState::Submitted | JobState::Running | JobState::Cancelling) => {
                    "d detach (the job keeps running)"
                }
                _ => "d detach (close it here)",
            };
            out.push(Line::from(vec![
                Span::styled(cancel, theme.accent()),
                Span::styled(format!(" {} ", theme.glyph("·", "-")), theme.dim()),
                Span::styled(detach, theme.accent()),
            ]));
        }
        None => out.push(Line::from(Span::styled(
            "no job attached: this is a progress file, not a job",
            theme.dim(),
        ))),
    }
    out
}
