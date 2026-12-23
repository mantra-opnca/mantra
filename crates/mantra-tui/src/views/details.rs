//! The inspector: what the selected artifact says about itself, section by section, with the
//! objective and every quantity under its own name.

use super::{fmt_num, heading, kv, kv_styled, panel, short_hash};
use crate::app::{App, Focus};
use crate::open::Opened;
use crate::theme::{kind_of_status, StateKind};
use ratatui::layout::Rect;
use ratatui::text::{Line, Span};
use ratatui::widgets::Paragraph;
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
    if app.strip_is_comparison() {
        out.extend(super::compare::inspector_lines(app));
    }
    out.push(heading("General", theme));
    if let Some((project, attempt)) = entry.project_run() {
        out.push(kv("attempt", attempt.to_string(), KEY, theme));
        out.push(kv("project", project.display().to_string(), KEY, theme));
        if let Some(letter) = app.mark_letter(app.selected) {
            out.push(kv("marked", format!("{letter} (comparison)"), KEY, theme));
        }
    }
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
    if let Some(point) = app.cursor_point() {
        out.push(heading("Plot cursor", theme));
        out.push(kv("series", point.series, KEY, theme));
        out.push(kv("x", fmt_num(point.x), KEY, theme));
        out.push(kv("y", fmt_num(point.y), KEY, theme));
        if let Some(label) = point.label {
            out.push(kv("record", label, KEY, theme));
        }
        if let Some(endpoint) = &point.endpoint {
            out.push(kv("endpoint", endpoint.clone(), KEY, theme));
        }
        // The predictions at the record under the cursor, from the artifact's own reports.
        if let (Some(subject), Some(row)) = (point.subject, point.source_row) {
            if let Some((ipred, pred)) = app.predictions_at(&subject, row) {
                if let Some(ipred) = ipred {
                    out.push(kv("ipred", fmt_num(ipred), KEY, theme));
                }
                if let Some(pred) = pred {
                    out.push(kv("pred", fmt_num(pred), KEY, theme));
                }
            }
        }
    }
    match entry {
        Opened::Bundle(b) => {
            if let Some(cut) = &b.data_cut {
                out.push(heading("Analysis data (the run's data cut)", theme));
                out.push(kv("view", short_hash(&cut.view_id), KEY, theme));
                for line in &cut.selection {
                    out.push(kv("selection", line.clone(), KEY, theme));
                }
                out.push(kv(
                    "effective",
                    format!("{} records, {} subjects", cut.records, cut.subjects),
                    KEY,
                    theme,
                ));
                out.push(kv("digest", short_hash(&cut.digest), KEY, theme));
                out.push(kv("revision", short_hash(&cut.revision_id), KEY, theme));
                out.push(kv("analysis", short_hash(&cut.analysis_id), KEY, theme));
                if app.subject.is_some() || app.x_window.is_some() {
                    out.push(Line::from(Span::styled(
                        "the subject and time window above filter the display only",
                        theme.dim(),
                    )));
                }
            }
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
            // A stage result that is not a marginal fit (issue #339): what it estimates and why a
            // fit's views have nothing to read in it.
            if let Some(stage) = &b.stage {
                out.push(heading("Stage result", theme));
                out.push(kv("objective", stage.objective_name.clone(), KEY, theme));
                let kind = serde_json::to_value(stage.kind)
                    .ok()
                    .and_then(|v| v.as_str().map(str::to_string))
                    .unwrap_or_default();
                out.push(kv("stage", kind, KEY, theme));
                out.push(kv(
                    "converged",
                    if stage.converged { "yes" } else { "no" }.to_string(),
                    KEY,
                    theme,
                ));
                out.push(kv("stopped", stage.terminal_reason.clone(), KEY, theme));
                out.push(Line::from(Span::styled(
                    format!("  {}", stage.reading),
                    theme.dim(),
                )));
            }
            if let Some(report) = &b.simulation {
                simulation_lines(&mut out, report, app);
            }
            if let Some(report) = &b.diagnostics {
                diagnostics_lines(&mut out, report, app);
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
        Opened::Binding(b) => binding_lines(&mut out, b, app),
        Opened::Model(m) => {
            out.push(heading("Model", theme));
            if let Some(word) = app.draft_word() {
                out.push(kv_styled(
                    "editing",
                    Span::styled(
                        format!("{word}; this pane is the file as read"),
                        theme.state(StateKind::Warn),
                    ),
                    KEY,
                    theme,
                ));
            }
            out.push(kv("id", m.model.scientific_model.id.0.clone(), KEY, theme));
            out.push(kv("file", m.path.display().to_string(), KEY, theme));
            out.push(kv("schema", m.model.schema_version.clone(), KEY, theme));
            draft_hashes(&mut out, app, m.model_semantic_hash.as_deref());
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
            match &m.compile_error {
                None => out.push(kv("compiles", "yes", KEY, theme)),
                Some(reason) => {
                    out.push(kv_styled(
                        "compiles",
                        Span::styled("no", theme.state(StateKind::Warn)),
                        KEY,
                        theme,
                    ));
                    out.push(Line::from(Span::styled(
                        format!("  {reason}"),
                        theme.state(StateKind::Warn),
                    )));
                }
            }
            for notice in &m.compilation_notices {
                out.push(Line::from(Span::styled(
                    format!("  notice: {notice}"),
                    theme.state(StateKind::Warn),
                )));
            }
            out.push(Line::from(Span::styled(
                "  M the model view; open MODEL EVENTS for its plots",
                theme.dim(),
            )));
        }
        Opened::ModelEvents(m) => {
            out.push(heading("Model", theme));
            if let Some(word) = app.draft_word() {
                out.push(kv_styled(
                    "editing",
                    Span::styled(
                        format!("{word}; the plots and this pane are the file as read"),
                        theme.state(StateKind::Warn),
                    ),
                    KEY,
                    theme,
                ));
            }
            out.push(kv("id", m.model.scientific_model.id.0.clone(), KEY, theme));
            out.push(kv("schema", m.model.schema_version.clone(), KEY, theme));
            draft_hashes(&mut out, app, m.model_semantic_hash.as_deref());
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
        Opened::Simulation(s) => {
            simulation_lines(&mut out, &s.report, app);
            out.push(heading("Provenance", theme));
            out.push(kv("model", s.report.model_id.0.clone(), KEY, theme));
            out.push(kv(
                "model hash",
                short_hash(&s.report.model_hash),
                KEY,
                theme,
            ));
        }
        Opened::Diagnostics(d) => {
            diagnostics_lines(&mut out, &d.report, app);
            out.push(heading("Provenance", theme));
            out.push(kv("model", d.report.model_id.clone(), KEY, theme));
            out.push(kv(
                "model hash",
                short_hash(&d.report.model_hash),
                KEY,
                theme,
            ));
        }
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
                    out.push(kv("result", request.result.path(), KEY, theme));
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

/// A data binding previewed: what was read, what it became, by which declared rules, and
/// the source row of the record the strip is on. Nothing here is written until `bind save`.
fn binding_lines(out: &mut Vec<Line<'static>>, b: &crate::open::BindingEntry, app: &App) {
    let theme = &app.theme;
    let report = &b.report;
    out.push(heading("Binding (preview, nothing written)", theme));
    out.push(kv(
        "source",
        b.source_path.display().to_string(),
        KEY,
        theme,
    ));
    out.push(kv(
        "profile",
        b.profile_path.display().to_string(),
        KEY,
        theme,
    ));
    if let Some(definitions) = &b.definitions_path {
        out.push(kv(
            "unit defs",
            definitions.display().to_string(),
            KEY,
            theme,
        ));
    }
    out.push(kv(
        "source sha",
        short_hash(&report.source_hash),
        KEY,
        theme,
    ));
    out.push(kv(
        "profile sha",
        short_hash(&report.profile_hash),
        KEY,
        theme,
    ));
    match &report.semantic_event_fingerprint {
        Some(fingerprint) => out.push(kv("events", short_hash(fingerprint), KEY, theme)),
        None => out.push(kv_styled(
            "events",
            theme.state_span(StateKind::Fail, "none: the binding failed"),
            KEY,
            theme,
        )),
    }
    if !b.bound() {
        out.push(heading("Refused", theme));
        for diagnostic in &report.diagnostics {
            out.push(Line::from(Span::styled(
                diagnostic.message.clone(),
                theme.state(StateKind::Fail),
            )));
        }
        out.push(Line::from(Span::styled(
            "fix the source or the profile, then `refresh` (r)",
            theme.dim(),
        )));
        return;
    }
    out.push(heading("Records", theme));
    out.push(kv(
        "source rows",
        report.source_record_count.to_string(),
        KEY,
        theme,
    ));
    out.push(kv(
        "canonical",
        report.canonical_record_count.to_string(),
        KEY,
        theme,
    ));
    for (state, count) in &report.state_counts {
        out.push(kv(&format!("  {state}"), count.to_string(), KEY, theme));
    }
    out.push(kv("subjects", app.subjects().len().to_string(), KEY, theme));
    if let Some((subject, row)) = app.strip_record().filter(|_| b.bound()) {
        out.push(heading("Selected record (event table)", theme));
        out.push(kv("subject", subject, KEY, theme));
        out.push(kv(
            "row",
            format!(
                "data row {row} (counted from 0 after the header), line {} of the file",
                row + 2
            ),
            KEY,
            theme,
        ));
        out.push(kv("header", b.header.clone(), KEY, theme));
        if let Some(line) = b.rows.get(row as usize) {
            out.push(kv("as written", line.clone(), KEY, theme));
        }
        if let Some(lineage) = b.lineage_of(row as usize) {
            out.push(kv(
                "became",
                format!("{} canonical record(s)", lineage.canonical_indices.len()),
                KEY,
                theme,
            ));
            for derivation in &lineage.derivations {
                out.push(Line::from(Span::styled(
                    format!("  rule: {derivation}"),
                    theme.dim(),
                )));
            }
        }
    }
    out.push(heading("Units", theme));
    for conversion in &report.conversions {
        let rule = if conversion.source_unit == conversion.canonical_unit {
            format!("{} (as written)", conversion.canonical_unit)
        } else {
            format!(
                "{} -> {} x{}{}",
                conversion.source_unit,
                conversion.canonical_unit,
                fmt_num(conversion.factor),
                if conversion.declared.is_some() {
                    " (declared)"
                } else {
                    ""
                }
            )
        };
        out.push(kv(
            &conversion.quantity,
            format!("{rule}, {} values", conversion.values_converted),
            KEY,
            theme,
        ));
    }
    let mut covariates: std::collections::BTreeMap<&str, usize> = Default::default();
    for entry in &report.covariate_lowering {
        *covariates.entry(entry.covariate.as_str()).or_default() += 1;
    }
    let mut series: std::collections::BTreeMap<&str, usize> = Default::default();
    for entry in &report.series_lowering {
        *series.entry(entry.series.as_str()).or_default() += 1;
    }
    if !covariates.is_empty() || !series.is_empty() {
        out.push(heading("Declared covariates and series", theme));
        out.push(Line::from(Span::styled(
            "records of their own, beside the rows' observations and doses: why canonical records outnumber source rows",
            theme.dim(),
        )));
        for (name, count) in covariates {
            out.push(kv(name, format!("{count} values (covariate)"), KEY, theme));
        }
        for (name, count) in series {
            out.push(kv(name, format!("{count} events (series)"), KEY, theme));
        }
    }
}

/// The semantic hash of the file as read, and the draft's beside it while one is edited.
fn draft_hashes(out: &mut Vec<Line<'static>>, app: &App, file: Option<&str>) {
    let theme = &app.theme;
    match (app.draft(), file) {
        (Some(draft), file) => {
            out.push(kv(
                "file hash",
                format!(
                    "{} (the file as read)",
                    file.map(short_hash).unwrap_or_default()
                ),
                KEY,
                theme,
            ));
            out.push(kv(
                "draft hash",
                format!(
                    "{} ({}, not saved)",
                    draft
                        .entry
                        .model_semantic_hash
                        .as_deref()
                        .map(short_hash)
                        .unwrap_or_else(|| "none".into()),
                    draft.word()
                ),
                KEY,
                theme,
            ));
        }
        (None, Some(hash)) => out.push(kv("semantic hash", short_hash(hash), KEY, theme)),
        (None, None) => {}
    }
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
            app.shown(&parameter.id),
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
    } else if let Some(reason) = &fit.uncertainty_unavailable {
        // The fit was kept and its uncertainty step ended in a named error (issue #323).
        out.push(heading("Uncertainty", theme));
        out.push(kv_styled(
            "report",
            theme.state_span(kind_of_status("unavailable"), "unavailable"),
            KEY,
            theme,
        ));
        out.push(kv("error", reason.clone(), KEY, theme));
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
                format!("{} {warning}", theme.state_glyph(StateKind::Warn)),
                theme.state(StateKind::Warn),
            )));
        }
    }
    // Every captured failure stays in the denominator and is listed by subject.
    if let Some(population) = &fit.population_evaluation {
        if !population.failures.is_empty() {
            out.push(heading(
                &format!("Failures ({})", population.failures.len()),
                theme,
            ));
            for failure in &population.failures {
                let subject = failure
                    .get("subject")
                    .and_then(|s| s.as_str())
                    .unwrap_or("?");
                let message = failure
                    .get("message")
                    .or_else(|| failure.get("error"))
                    .and_then(|m| m.as_str())
                    .unwrap_or("captured failure");
                out.push(Line::from(Span::styled(
                    format!("✕ {subject}: {message}"),
                    theme.state(StateKind::Fail),
                )));
            }
        }
    }
}

fn simulation_lines(
    out: &mut Vec<Line<'static>>,
    report: &mantra_api::engine::SimulationReport,
    app: &App,
) {
    let theme = &app.theme;
    out.push(heading("Simulation", theme));
    let provenance = &report.provenance;
    out.push(kv(
        "replicates",
        provenance.replicates.to_string(),
        KEY,
        theme,
    ));
    out.push(kv("seed", provenance.seed.to_string(), KEY, theme));
    out.push(kv("rng", provenance.rng_algorithm.clone(), KEY, theme));
    out.push(kv(
        "random effects",
        if provenance.with_random_effects {
            "drawn"
        } else {
            "held at zero"
        },
        KEY,
        theme,
    ));
    out.push(kv(
        "residual noise",
        if provenance.with_residual_noise {
            "drawn"
        } else {
            "none"
        },
        KEY,
        theme,
    ));
    out.push(kv("records", report.records.len().to_string(), KEY, theme));
    out.push(kv("subjects", app.subjects().len().to_string(), KEY, theme));
    if let Some(k) = app.replicate {
        out.push(kv("replicate shown", k.to_string(), KEY, theme));
    }
    let failures = report.failures.len();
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
    if let Some(reason) = &report.simulation_failure {
        out.push(Line::from(Span::styled(
            format!("✕ simulation failed: {reason}"),
            theme.state(StateKind::Fail),
        )));
    }
    if failures > 0 {
        out.push(heading(&format!("Failures ({failures})"), theme));
        for failure in &report.failures {
            out.push(Line::from(Span::styled(
                format!(
                    "✕ {} replicate {}: {}",
                    failure.subject.0, failure.replicate, failure.message
                ),
                theme.state(StateKind::Fail),
            )));
        }
    }
}

fn diagnostics_lines(
    out: &mut Vec<Line<'static>>,
    report: &mantra_api::engine::diagnostics::PopulationDiagnostics,
    app: &App,
) {
    let theme = &app.theme;
    out.push(heading("Diagnostics", theme));
    out.push(kv("residual shown", app.residual.name(), KEY, theme));
    out.push(kv(
        "records",
        report.residuals.len().to_string(),
        KEY,
        theme,
    ));
    out.push(kv(
        "subjects",
        report.subjects.len().to_string(),
        KEY,
        theme,
    ));
    out.push(kv(
        "epsilon shrinkage",
        format!(
            "{:.1}% SD over {} observations",
            report.epsilon_shrinkage.sd_shrinkage_percent,
            report.epsilon_shrinkage.observation_count
        ),
        KEY,
        theme,
    ));
    out.push(heading("Eta shrinkage", theme));
    out.push(Line::from(Span::styled(
        format!(
            "{:<12} {:>8} {:>10} {:>10}",
            "effect", "sd %", "emp. sd", "pop. sd"
        ),
        theme.dim(),
    )));
    for effect in &report.eta_shrinkage {
        out.push(Line::from(format!(
            "{:<12} {:>8.1} {:>10} {:>10}",
            app.shown(&effect.name),
            effect.sd_shrinkage_percent,
            fmt_num(effect.empirical_sd),
            fmt_num(effect.population_sd)
        )));
    }
    if let Some(subject) = &app.subject {
        if let Some(s) = report.subjects.iter().find(|s| &s.subject.0 == subject) {
            out.push(heading("Subject diagnostics", theme));
            out.push(kv(
                "eta",
                s.eta
                    .iter()
                    .map(|e| fmt_num(*e))
                    .collect::<Vec<_>>()
                    .join(" "),
                KEY,
                theme,
            ));
            out.push(kv(
                "shrinkage %",
                s.individual_shrinkage_percent
                    .iter()
                    .map(|e| format!("{e:.1}"))
                    .collect::<Vec<_>>()
                    .join(" "),
                KEY,
                theme,
            ));
            out.push(kv(
                "info. distance",
                fmt_num(s.information_distance),
                KEY,
                theme,
            ));
        }
    }
    if !report.unavailable_residuals.is_empty() {
        out.push(heading(
            &format!("Warnings ({})", report.unavailable_residuals.len()),
            theme,
        ));
        for unavailable in &report.unavailable_residuals {
            out.push(Line::from(Span::styled(
                format!(
                    "{} {} unavailable for {} records: {}",
                    theme.state_glyph(StateKind::Warn),
                    unavailable.residual,
                    unavailable.affected_records,
                    unavailable.reason
                ),
                theme.state(StateKind::Warn),
            )));
        }
    }
}

pub fn render(frame: &mut Frame, area: Rect, app: &App) {
    let focused = app.focus == Focus::Details;
    // While a comparison is shown the pane is the pair's, not the selected run's.
    let comparison = app
        .comparison
        .as_ref()
        .filter(|_| app.strip_is_comparison());
    let (title, context) = match comparison {
        Some(state) => (
            "comparison",
            Some(format!("A vs {}", state.candidate_letter())),
        ),
        None => ("details", app.selected_entry().map(|e| e.name())),
    };
    // A pane with more below than it shows says so, and how to reach it.
    let rows = area.height.saturating_sub(2) as usize;
    let width = area.width.saturating_sub(2).max(1) as usize;
    let lines = super::wrap_lines(lines(app), width);
    let max_scroll = lines.len().saturating_sub(rows);
    app.scroll_max.details.set(max_scroll as u16);
    let scroll = (app.details_scroll as usize).min(max_scroll);
    let more = (max_scroll > scroll).then(|| {
        format!(
            " {} {} more (Tab here, then {}) ",
            app.theme.glyph("↓", "v"),
            max_scroll - scroll,
            app.theme.glyph("↓", "down")
        )
    });
    let mut block = panel(title, context, focused, &app.theme);
    if let Some(more) = more {
        block = block.title_bottom(
            ratatui::text::Line::from(ratatui::text::Span::styled(more, app.theme.dim()))
                .right_aligned(),
        );
    }
    let paragraph = Paragraph::new(lines)
        .block(block)
        .scroll((scroll as u16, 0));
    frame.render_widget(paragraph, area);
}
