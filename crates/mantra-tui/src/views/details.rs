//! The inspector: what the selected artifact says about itself, section by section, with the
//! objective and every quantity under its own name.

use super::{fmt_num, heading, kv, kv_styled, panel, short_hash};
use crate::app::{App, Focus};
use crate::open::Opened;
use crate::theme::{kind_of_status, StateKind};
use ratatui::layout::Rect;
use ratatui::text::{Line, Span};
use ratatui::widgets::{Paragraph, Wrap};
use ratatui::Frame;

const KEY: usize = 14;

pub fn lines(app: &App) -> Vec<Line<'static>> {
    let theme = &app.theme;
    let Some(entry) = app.selected_entry() else {
        return vec![Line::from(Span::styled(
            "nothing opened: `open PATH` in the palette",
            theme.dim(),
        ))];
    };
    let mut out: Vec<Line<'static>> = Vec::new();
    out.push(heading("General", theme));
    out.push(kv("name", entry.name(), KEY, theme));
    out.push(kv("kind", entry.kind_word(), KEY, theme));
    let status = entry.status_word();
    out.push(kv_styled(
        "execution",
        theme.state_span(kind_of_status(&status), &status),
        KEY,
        theme,
    ));
    out.push(kv("path", entry.path().display().to_string(), KEY, theme));
    if let Some(subject) = &app.subject {
        out.push(heading("Subject", theme));
        out.push(kv("selected", subject.clone(), KEY, theme));
        if let Some(population) = entry.fit().and_then(|f| f.population_evaluation.as_ref()) {
            if let Some(s) = population.subjects.iter().find(|s| &s.subject == subject) {
                let word = match s.converged {
                    Some(true) => "converged",
                    Some(false) => "not converged",
                    None => "n/a",
                };
                out.push(kv_styled(
                    "mode search",
                    theme.state_span(kind_of_status(word), word),
                    KEY,
                    theme,
                ));
                if let Some(iterations) = s.iterations {
                    out.push(kv("iterations", iterations.to_string(), KEY, theme));
                }
                out.push(kv(
                    "predictions",
                    s.predictions.len().to_string(),
                    KEY,
                    theme,
                ));
            }
        }
    }
    if let Some((name, x, y, label)) = app.cursor_point() {
        out.push(heading("Cursor", theme));
        out.push(kv("series", name, KEY, theme));
        out.push(kv("x", fmt_num(x), KEY, theme));
        out.push(kv("y", fmt_num(y), KEY, theme));
        if let Some(label) = label {
            out.push(kv("record", label, KEY, theme));
        }
    }
    match entry {
        Opened::Bundle(b) => {
            out.push(kv("command", b.manifest.command.clone(), KEY, theme));
            out.push(kv("created", b.manifest.created_at.clone(), KEY, theme));
            out.push(kv("engine", b.manifest.engine_version.clone(), KEY, theme));
            out.push(heading("Verification", theme));
            let word = if b.verification.valid {
                "valid"
            } else {
                "invalid"
            };
            out.push(kv_styled(
                "bundle",
                theme.state_span(kind_of_status(word), word),
                KEY,
                theme,
            ));
            out.push(kv(
                "files",
                format!("{} verified", b.verification.verified_files),
                KEY,
                theme,
            ));
            for error in &b.verification.errors {
                out.push(Line::from(Span::styled(
                    format!("  {error}"),
                    theme.state(StateKind::Fail),
                )));
            }
            for problem in &b.problems {
                out.push(Line::from(Span::styled(
                    format!("  {problem}"),
                    theme.state(StateKind::Warn),
                )));
            }
            if let Some(fit) = &b.fit {
                fit_lines(&mut out, fit, b.uncertainty.as_ref(), app);
            }
            out.push(heading("Provenance", theme));
            out.push(kv("model", b.manifest.model.model_id.clone(), KEY, theme));
            out.push(kv(
                "semantic hash",
                short_hash(&b.manifest.model.semantic_hash),
                KEY,
                theme,
            ));
            out.push(kv(
                "events",
                format!(
                    "{} records, {} subjects",
                    b.manifest.events.record_count, b.manifest.events.subject_count
                ),
                KEY,
                theme,
            ));
            out.push(kv(
                "events sha256",
                short_hash(&b.manifest.events.sha256),
                KEY,
                theme,
            ));
            out.push(kv(
                "policy sha256",
                short_hash(&b.manifest.runtime_policy.sha256),
                KEY,
                theme,
            ));
            if let Some(commit) = &b.manifest.environment.git_commit {
                out.push(kv("git", short_hash(commit), KEY, theme));
            }
            out.push(kv(
                "host",
                format!(
                    "{} {}",
                    b.manifest.environment.os, b.manifest.environment.arch
                ),
                KEY,
                theme,
            ));
            for notice in &b.manifest.model.compilation_notices {
                out.push(Line::from(Span::styled(
                    format!("  notice: {}", notice.reason),
                    theme.state(StateKind::Warn),
                )));
            }
            out.push(kv(
                "warnings",
                b.manifest.warnings_count.to_string(),
                KEY,
                theme,
            ));
            let failures = b.manifest.failures_count;
            out.push(kv_styled(
                "failures",
                Span::styled(
                    failures.to_string(),
                    if failures > 0 {
                        theme.state(StateKind::Fail)
                    } else {
                        theme.state(StateKind::Neutral)
                    },
                ),
                KEY,
                theme,
            ));
        }
        Opened::ModelEvents(m) => {
            out.push(heading("Model", theme));
            out.push(kv("id", m.model.scientific_model.id.0.clone(), KEY, theme));
            out.push(kv("schema", m.model.schema_version.clone(), KEY, theme));
            if let Some(hash) = &m.model_semantic_hash {
                out.push(kv("semantic hash", short_hash(hash), KEY, theme));
            }
            out.push(kv(
                "parameters",
                m.model.scientific_model.parameters.len().to_string(),
                KEY,
                theme,
            ));
            out.push(kv(
                "random effects",
                m.model.scientific_model.random_effects.len().to_string(),
                KEY,
                theme,
            ));
            out.push(kv(
                "endpoints",
                m.model.scientific_model.endpoints.len().to_string(),
                KEY,
                theme,
            ));
            for notice in &m.compilation_notices {
                out.push(Line::from(Span::styled(
                    format!("  notice: {notice}"),
                    theme.state(StateKind::Warn),
                )));
            }
            out.push(heading("Events", theme));
            out.push(kv("file", m.events_path.display().to_string(), KEY, theme));
            out.push(kv("schema", m.events.schema_version.clone(), KEY, theme));
            out.push(kv(
                "records",
                m.events.records.len().to_string(),
                KEY,
                theme,
            ));
            out.push(kv("subjects", app.subjects().len().to_string(), KEY, theme));
            if let Some(units) = &m.events.units {
                out.push(kv(
                    "units",
                    format!(
                        "time {}, amount {}, conc. {}",
                        units.time, units.amount, units.concentration
                    ),
                    KEY,
                    theme,
                ));
            }
        }
        Opened::FitOutput(f) => fit_lines(&mut out, &f.fit, None, app),
        Opened::Progress(p) => {
            out.push(heading("Progress", theme));
            out.push(kv(
                "command",
                p.tail.command.clone().unwrap_or_default(),
                KEY,
                theme,
            ));
            out.push(kv(
                "events read",
                p.tail
                    .last_event
                    .as_ref()
                    .map(|e| e.sequence + 1)
                    .unwrap_or(0)
                    .to_string(),
                KEY,
                theme,
            ));
            out.push(kv(
                "unparsed lines",
                p.tail.unparsed_lines.to_string(),
                KEY,
                theme,
            ));
            if let Some((dir, files)) = &p.job {
                out.push(heading("Job", theme));
                out.push(kv("directory", dir.display().to_string(), KEY, theme));
                if let Some(request) = &files.request {
                    out.push(kv("argv", request.argv.join(" "), KEY, theme));
                    out.push(kv("result", request.result.path().to_string(), KEY, theme));
                }
                for (name, error) in &files.unreadable {
                    out.push(Line::from(Span::styled(
                        format!("  {name}: {error}"),
                        theme.state(StateKind::Fail),
                    )));
                }
            }
        }
        Opened::Invalid { reason, .. } => {
            out.push(heading("Problem", theme));
            out.push(Line::from(Span::styled(
                reason.clone(),
                theme.state(StateKind::Fail),
            )));
        }
    }
    out
}

fn fit_lines(
    out: &mut Vec<Line<'static>>,
    fit: &crate::open::FitSummary,
    uncertainty: Option<&crate::open::UncertaintySummary>,
    app: &App,
) {
    let theme = &app.theme;
    out.push(heading("Fit", theme));
    out.push(kv("objective", fit.objective_name(), KEY, theme));
    let word = fit.convergence_word();
    out.push(kv_styled(
        "convergence",
        theme.state_span(
            kind_of_status(if word.starts_with("converged") {
                "converged"
            } else {
                word
            }),
            word,
        ),
        KEY,
        theme,
    ));
    out.push(kv("value", fmt_num(fit.objective), KEY, theme));
    out.push(kv(
        "iterations",
        format!(
            "{} ({} rejected)",
            fit.iterations.len(),
            fit.rejected_iterations()
        ),
        KEY,
        theme,
    ));
    if let Some(gradient) = fit.last_gradient_norm() {
        out.push(kv("gradient norm", fmt_num(gradient), KEY, theme));
    }
    if let Some(optimizer) = &fit.optimizer {
        out.push(kv("optimizer", optimizer.clone(), KEY, theme));
    }
    if let Some(population) = &fit.population_evaluation {
        out.push(kv(
            "subjects",
            format!(
                "{} evaluated, {} failed of {}",
                population.evaluated_subjects,
                population.failed_subjects,
                population.total_subjects
            ),
            KEY,
            theme,
        ));
    }
    if let Some(execution) = &fit.execution {
        out.push(kv("execution", execution.to_string(), KEY, theme));
    }
    out.push(heading("Parameters", theme));
    out.push(Line::from(Span::styled(
        format!("{:<12} {:>12} {:>8}  unit", "name", "estimate", "rse%"),
        theme.dim(),
    )));
    for parameter in fit.parameters() {
        let rse = uncertainty
            .and_then(|u| u.percent_rse.get(&parameter.id))
            .map(|r| format!("{r:.1}"))
            .unwrap_or_else(|| "—".into());
        out.push(Line::from(format!(
            "{:<12} {:>12} {:>8}  {}",
            parameter.id,
            fmt_num(parameter.value),
            rse,
            parameter.unit_symbol().unwrap_or_default()
        )));
    }
    if let Some(uncertainty) = uncertainty {
        out.push(heading("Uncertainty", theme));
        if let Some(status) = &uncertainty.status {
            out.push(kv("status", status.clone(), KEY, theme));
        }
        let word = match uncertainty.qualified {
            Some(true) => "qualified",
            Some(false) => "not qualified",
            None => "n/a",
        };
        out.push(kv_styled(
            "report",
            theme.state_span(
                kind_of_status(if word == "qualified" { "ok" } else { word }),
                word,
            ),
            KEY,
            theme,
        ));
        if let Some(metric) = &uncertainty.metric_outcome {
            out.push(kv("metric", metric.clone(), KEY, theme));
        }
    }
    let warnings: Vec<String> = fit
        .boundary_diagnostics
        .iter()
        .cloned()
        .chain(fit.audit_message())
        .collect();
    if !warnings.is_empty() {
        out.push(heading(&format!("Warnings ({})", warnings.len()), theme));
        for warning in warnings {
            out.push(Line::from(Span::styled(
                format!("△ {warning}"),
                theme.state(StateKind::Warn),
            )));
        }
    }
}

pub fn render(frame: &mut Frame, area: Rect, app: &App) {
    let focused = app.focus == Focus::Details;
    let context = app.selected_entry().map(|e| e.name());
    let block = panel("details", context, focused, &app.theme);
    let paragraph = Paragraph::new(lines(app))
        .block(block)
        .wrap(Wrap { trim: false })
        .scroll((app.details_scroll, 0));
    frame.render_widget(paragraph, area);
}
