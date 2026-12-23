//! A stage result and a pipeline's result in the inspector, each by its own law: a recovery
//! stage's point, a reference stage's, an evaluation that moved nothing, a bound, a posterior
//! sample, a support distribution. Every word is the result's own; none of them is shown as a
//! marginal fit, and a sample or an evaluation is never said to have converged.

use super::{fmt_num, heading, kv, kv_styled};
use crate::app::{App, Focus};
use crate::open::Opened;
use crate::theme::StateKind;
use mantra_api::fit::pipeline::{PipelineResult, StageOutcome};
use mantra_api::fit::stage::{StageKind, StagePayload, StageResult};
use ratatui::layout::Rect;
use ratatui::text::{Line, Span};
use ratatui::Frame;

const KEY: usize = 15;
/// The widest a cell of a document's table is before its middle is elided.
const CELL: usize = 28;

/// A stage kind in words.
pub fn kind_word(kind: StageKind) -> &'static str {
    match kind {
        StageKind::MarginalFit => "marginal fit",
        StageKind::StructuredFit => "structured marginal fit",
        StageKind::FirstOrderGaussian => "first-order Gaussian fit",
        StageKind::IterativeTwoStage => "iterative two-stage recovery",
        StageKind::Saem => "SAEM reference stage",
        StageKind::ImportanceEvaluation => "importance-sampling evaluation",
        StageKind::ImportanceEm => "importance-sampling EM",
        StageKind::Variational => "variational bound",
        StageKind::PosteriorSample => "posterior sample",
        StageKind::SupportDistribution => "support distribution (NPAG)",
    }
}

/// What a stage of this kind is, in one line, as its capability states it.
fn standing_note(kind: StageKind) -> &'static str {
    match kind {
        StageKind::MarginalFit | StageKind::StructuredFit => {
            "a fit of the marginal integral under the objective named"
        }
        StageKind::FirstOrderGaussian => {
            "an estimate of this first-order law, never of a marginal objective"
        }
        StageKind::IterativeTwoStage => {
            "a recovery stage: its point starts a later stage and is never a final estimate"
        }
        StageKind::Saem => {
            "a reference stage, never the production estimator: a completed schedule is not convergence"
        }
        StageKind::ImportanceEvaluation => {
            "an evaluation at the point given: it moved no parameter and is no fit"
        }
        StageKind::ImportanceEm => {
            "Monte Carlo EM: its objective is one evaluation at its last iterate"
        }
        StageKind::Variational => {
            "a bound, never a marginal likelihood, and never ranked against one"
        }
        StageKind::PosteriorSample => {
            "draws of the joint posterior under its prior: a sample, never an estimate"
        }
        StageKind::SupportDistribution => {
            "a discrete mixing distribution on its support: no Gaussian Omega is estimated"
        }
    }
}

/// The stage's one-word state for a list: how it ended, in the word its law allows.
pub fn state_word(result: &StageResult) -> (String, StateKind) {
    let header = &result.header;
    match &result.payload {
        StagePayload::PosteriorSample(sample) => {
            if sample.qualification.qualified {
                ("sample qualified".into(), StateKind::Ok)
            } else {
                ("sample not qualified".into(), StateKind::Warn)
            }
        }
        StagePayload::ImportanceEvaluation(evaluation) => {
            if evaluation.qualified {
                ("evaluation qualified".into(), StateKind::Ok)
            } else {
                ("evaluation not qualified".into(), StateKind::Warn)
            }
        }
        StagePayload::Saem(_) | StagePayload::ImportanceEm(_) | StagePayload::Variational(_) => {
            if header.converged {
                ("stationary".into(), StateKind::Ok)
            } else {
                (
                    format!("not stationary ({})", header.terminal_reason),
                    StateKind::Warn,
                )
            }
        }
        StagePayload::SupportDistribution(_) => {
            if header.converged {
                ("grid converged".into(), StateKind::Ok)
            } else {
                (
                    format!("grid not converged ({})", header.terminal_reason),
                    StateKind::Warn,
                )
            }
        }
        StagePayload::MarginalFit(_)
        | StagePayload::StructuredFit(_)
        | StagePayload::FirstOrderGaussian(_)
        | StagePayload::IterativeTwoStage(_) => {
            if header.converged {
                ("converged".into(), StateKind::Ok)
            } else {
                ("not converged".into(), StateKind::Warn)
            }
        }
    }
}

fn opt(value: Option<f64>) -> String {
    value.map(fmt_num).unwrap_or_else(|| "n/a".into())
}

fn warn(out: &mut Vec<Line<'static>>, text: String, app: &App) {
    out.push(Line::from(Span::styled(
        format!("{} {text}", app.theme.state_glyph(StateKind::Warn)),
        app.theme.state(StateKind::Warn),
    )));
}

fn prior_line(
    out: &mut Vec<Line<'static>>,
    prior: Option<&mantra_api::fit::population_prior::PopulationPriorRecord>,
    app: &App,
) {
    if let Some(prior) = prior {
        out.push(kv("minimized", prior.objective.clone(), KEY, &app.theme));
        out.push(kv(
            "its parts",
            format!(
                "likelihood {}, prior {}",
                fmt_num(prior.components.likelihood),
                fmt_num(prior.components.population_prior)
            ),
            KEY,
            &app.theme,
        ));
    }
}

/// The page of one stage result. `reading` is the refusal every reader of a marginal fit
/// gives it, where it is not one.
pub fn stage_lines(
    out: &mut Vec<Line<'static>>,
    result: &StageResult,
    reading: Option<&str>,
    app: &App,
) {
    let theme = &app.theme;
    let header = &result.header;
    let kind = result.payload.kind();
    out.push(heading("Stage result", theme));
    out.push(kv("stage", header.stage_id.clone(), KEY, theme));
    out.push(kv("objective", header.objective_name.clone(), KEY, theme));
    out.push(kv("kind", kind_word(kind).to_string(), KEY, theme));
    let (word, state) = state_word(result);
    out.push(kv_styled(
        "state",
        theme.state_span(state, &word),
        KEY,
        theme,
    ));
    out.push(kv("stopped", header.terminal_reason.clone(), KEY, theme));
    out.push(kv("optimizer", header.optimizer.clone(), KEY, theme));
    out.push(kv(
        "subjects",
        format!(
            "{} of {} evaluated, {} failed",
            header
                .standing
                .total_subjects
                .saturating_sub(header.standing.failed_subjects),
            header.standing.total_subjects,
            header.standing.failed_subjects
        ),
        KEY,
        theme,
    ));
    out.push(Line::from(Span::styled(
        standing_note(kind).to_string(),
        theme.dim(),
    )));
    match &result.payload {
        StagePayload::MarginalFit(_) | StagePayload::StructuredFit(_) => {
            out.push(kv("value", opt(header.standing.objective), KEY, theme));
        }
        StagePayload::FirstOrderGaussian(fit) => {
            out.push(kv("value", fmt_num(fit.objective), KEY, theme));
            out.push(kv(
                "iterations",
                fit.iterations.len().to_string(),
                KEY,
                theme,
            ));
            out.push(kv(
                "uncertainty",
                if fit.uncertainty.is_some() {
                    "of this law's Fisher information, in the result"
                } else {
                    "none in the result"
                }
                .to_string(),
                KEY,
                theme,
            ));
            prior_line(out, fit.population_prior.as_deref(), app);
        }
        StagePayload::IterativeTwoStage(fit) => {
            out.push(kv("value", fmt_num(fit.objective), KEY, theme));
            out.push(kv("evaluator", fit.evaluator.clone(), KEY, theme));
            out.push(kv("surrogate", fit.surrogate.clone(), KEY, theme));
            out.push(kv(
                "iterations",
                fit.iterations.len().to_string(),
                KEY,
                theme,
            ));
            out.push(kv(
                "latent seed",
                if fit.latent_seed.is_some() {
                    "carried: it starts a following stage's searches"
                } else {
                    "none"
                }
                .to_string(),
                KEY,
                theme,
            ));
            prior_line(out, fit.population_prior.as_deref(), app);
        }
        StagePayload::Saem(fit) => {
            out.push(kv(
                "value",
                match fit.objective {
                    Some(value) => format!(
                        "{} ({}, once, at the last iterate)",
                        fmt_num(value),
                        fit.evaluator
                    ),
                    None => "not evaluated (marginal_evaluation: false)".to_string(),
                },
                KEY,
                theme,
            ));
            out.push(kv(
                "iterations",
                fit.iterations.len().to_string(),
                KEY,
                theme,
            ));
            match &fit.stationarity {
                Some(test) => {
                    out.push(kv(
                        "stationarity",
                        format!(
                            "{}: Newton decrement {} against {}",
                            if test.passed { "passed" } else { "not passed" },
                            opt(test.newton_decrement),
                            fmt_num(test.tolerance)
                        ),
                        KEY,
                        theme,
                    ));
                    if let Some(why) = &test.undecided {
                        out.push(kv("undecided", why.clone(), KEY, theme));
                    }
                }
                None => out.push(kv("stationarity", "not tested".to_string(), KEY, theme)),
            }
            if !fit.failures.is_empty() {
                warn(
                    out,
                    format!(
                        "{} subject update(s) failed of {} subjects",
                        fit.failures.len(),
                        fit.total_subjects
                    ),
                    app,
                );
            }
            prior_line(out, fit.population_prior.as_deref(), app);
        }
        StagePayload::ImportanceEvaluation(evaluation) => {
            evaluation_lines(out, evaluation, app);
        }
        StagePayload::ImportanceEm(fit) => {
            out.push(kv(
                "value",
                format!(
                    "{} (standard error {})",
                    fmt_num(fit.objective),
                    fmt_num(fit.objective_standard_error)
                ),
                KEY,
                theme,
            ));
            out.push(kv(
                "iterations",
                fit.iterations.len().to_string(),
                KEY,
                theme,
            ));
            out.push(kv(
                "draws",
                format!("{} evaluated", fit.draws_evaluated),
                KEY,
                theme,
            ));
            if !fit.failures.is_empty() {
                warn(
                    out,
                    format!(
                        "{} subject update(s) failed of {} subjects",
                        fit.failures.len(),
                        fit.total_subjects
                    ),
                    app,
                );
            }
            out.push(heading("Final evaluation", theme));
            evaluation_lines(out, &fit.final_evaluation, app);
            prior_line(out, fit.population_prior.as_deref(), app);
        }
        StagePayload::Variational(fit) => {
            out.push(kv(
                "bound",
                match fit.objective {
                    Some(value) => format!(
                        "{} (standard error {})",
                        fmt_num(value),
                        opt(fit.objective_standard_error)
                    ),
                    None => format!(
                        "none: a closing draw failed for {} subject(s)",
                        fit.closing_failures.len()
                    ),
                },
                KEY,
                theme,
            ));
            out.push(kv("divergence", fmt_num(fit.divergence), KEY, theme));
            out.push(kv(
                "iterations",
                fit.iterations.len().to_string(),
                KEY,
                theme,
            ));
            out.push(kv(
                "posteriors",
                format!(
                    "one Gaussian per subject: {} of {}",
                    fit.posteriors.len(),
                    fit.total_subjects
                ),
                KEY,
                theme,
            ));
            if !fit.prior_started_subjects.is_empty() {
                warn(
                    out,
                    format!(
                        "{} subject(s) started at the prior",
                        fit.prior_started_subjects.len()
                    ),
                    app,
                );
            }
            prior_line(out, fit.population_prior.as_deref(), app);
        }
        StagePayload::PosteriorSample(sample) => {
            let counts = &sample.counts;
            out.push(kv(
                "chains",
                format!(
                    "{} chains, {} warm-up and {} draws each",
                    counts.chains, counts.warmup, counts.draws
                ),
                KEY,
                theme,
            ));
            out.push(kv(
                "after warm-up",
                format!(
                    "{} divergences, {} failed transitions, {} failed proposals",
                    counts.divergences, counts.failed_transitions, counts.failed_proposals
                ),
                KEY,
                theme,
            ));
            out.push(kv(
                "model shown",
                serde_json::to_value(sample.output_model)
                    .ok()
                    .and_then(|v| v.as_str().map(|s| s.replace('_', " ")))
                    .unwrap_or_default(),
                KEY,
                theme,
            ));
            out.push(kv(
                "draws",
                format!(
                    "{} rows in {}",
                    sample.draws_artifact.rows, sample.draws_artifact.filename
                ),
                KEY,
                theme,
            ));
            out.push(heading("Posterior (natural scale)", theme));
            out.push(Line::from(Span::styled(
                format!(
                    "{:<12} {:>10} {:>10} {:>10} {:>10} {:>6} {:>7}",
                    "name", "mean", "sd", "q05", "q95", "R-hat", "ESS"
                ),
                theme.dim(),
            )));
            for natural in &sample.natural {
                let s = &natural.summary;
                out.push(Line::from(format!(
                    "{:<12} {:>10} {:>10} {:>10} {:>10} {:>6} {:>7}",
                    app.shown(&s.name),
                    fmt_num(s.mean),
                    fmt_num(s.sd),
                    fmt_num(s.q05),
                    fmt_num(s.q95),
                    s.r_hat
                        .map(|r| format!("{r:.3}"))
                        .unwrap_or_else(|| "n/a".into()),
                    s.ess_bulk
                        .map(|e| format!("{e:.0}"))
                        .unwrap_or_else(|| "n/a".into()),
                )));
            }
            if !sample.qualification.reasons.is_empty() {
                out.push(heading(
                    &format!(
                        "Why the sample is not qualified ({})",
                        sample.qualification.reasons.len()
                    ),
                    theme,
                ));
                for reason in &sample.qualification.reasons {
                    warn(out, reason.clone(), app);
                }
            }
        }
        StagePayload::SupportDistribution(support) => {
            out.push(kv(
                "log-likelihood",
                fmt_num(support.log_likelihood),
                KEY,
                theme,
            ));
            out.push(kv(
                "support",
                format!(
                    "{} points over {}",
                    support.support.len(),
                    support.effects.join(", ")
                ),
                KEY,
                theme,
            ));
            out.push(kv(
                "grid",
                format!(
                    "{} cycle(s); {} of {} evaluated points failed",
                    support.cycles.len(),
                    support.failed_points.len(),
                    support.evaluated_points
                ),
                KEY,
                theme,
            ));
            let certificate = &support.certificate;
            out.push(kv(
                "certificate",
                format!(
                    "on the grid: duality gap {}, largest directional derivative {}",
                    fmt_num(certificate.duality_gap),
                    fmt_num(certificate.largest_directional_derivative)
                ),
                KEY,
                theme,
            ));
            out.push(heading("Support points (by weight)", theme));
            let mut points: Vec<_> = support.support.iter().collect();
            points.sort_by(|a, b| b.weight.total_cmp(&a.weight));
            for point in points.iter().take(12) {
                out.push(Line::from(format!(
                    "{:>7.4}  {}",
                    point.weight,
                    point
                        .eta
                        .iter()
                        .map(|v| fmt_num(*v))
                        .collect::<Vec<_>>()
                        .join("  ")
                )));
            }
            if points.len() > 12 {
                out.push(Line::from(Span::styled(
                    format!("{} more points in the result", points.len() - 12),
                    theme.dim(),
                )));
            }
        }
    }
    // The shared parameters at the stage's reported point.
    let parameters = crate::open::parameters_of(&header.model);
    if !parameters.is_empty() {
        out.push(heading("Parameters (the stage's point)", theme));
        for parameter in &parameters {
            out.push(Line::from(format!(
                "{:<12} {:>12}  {}",
                app.shown(&parameter.id),
                fmt_num(parameter.value),
                parameter.unit_symbol().unwrap_or_default()
            )));
        }
    }
    if !header.held.is_empty() {
        out.push(kv("held", header.held.join(", "), KEY, theme));
    }
    if !header.boundary_diagnostics.is_empty() {
        out.push(heading(
            &format!("Warnings ({})", header.boundary_diagnostics.len()),
            theme,
        ));
        for warning in &header.boundary_diagnostics {
            warn(out, warning.clone(), app);
        }
    }
    if let Some(reading) = reading {
        out.push(heading("As a marginal fit", theme));
        out.push(Line::from(Span::styled(reading.to_string(), theme.dim())));
    }
}

fn evaluation_lines(
    out: &mut Vec<Line<'static>>,
    evaluation: &mantra_api::fit::ImportanceEvaluationResult,
    app: &App,
) {
    let theme = &app.theme;
    out.push(kv(
        "value",
        format!(
            "{} (standard error {}, expected bias of its log {})",
            fmt_num(evaluation.objective),
            fmt_num(evaluation.standard_error),
            fmt_num(evaluation.expected_bias)
        ),
        KEY,
        theme,
    ));
    out.push(kv(
        "draws",
        format!(
            "{} per subject; {} failed and {} of zero weight, all in the denominator",
            evaluation.draws_per_subject, evaluation.failed_draws, evaluation.zero_weight_draws
        ),
        KEY,
        theme,
    ));
    out.push(kv(
        "smallest ESS",
        fmt_num(evaluation.smallest_effective_sample_size),
        KEY,
        theme,
    ));
    out.push(kv_styled(
        "evaluation",
        if evaluation.qualified {
            theme.state_span(StateKind::Ok, "qualified")
        } else {
            theme.state_span(StateKind::Warn, "not qualified")
        },
        KEY,
        theme,
    ));
    for reason in &evaluation.unqualified {
        warn(out, reason.clone(), app);
    }
    prior_line(out, evaluation.population_prior.as_deref(), app);
}

/// The page of a pipeline's result: every declared stage in order with what became of it, the
/// hand-over into it, and the authoritative stage named, or that there is none.
pub fn pipeline_lines(out: &mut Vec<Line<'static>>, pipeline: &PipelineResult, app: &App) {
    let theme = &app.theme;
    out.push(heading("Pipeline", theme));
    out.push(kv(
        "stages",
        format!(
            "{} planned: {} ran, {} failed, {} not run",
            pipeline.planned, pipeline.ran, pipeline.failed, pipeline.not_run
        ),
        KEY,
        theme,
    ));
    out.push(match &pipeline.authoritative_stage {
        Some(id) => kv_styled(
            "authoritative",
            theme.state_span(StateKind::Ok, id),
            KEY,
            theme,
        ),
        None => kv_styled(
            "authoritative",
            theme.state_span(
                StateKind::Warn,
                "none: no final marginal-integral stage met its convergence rule",
            ),
            KEY,
            theme,
        ),
    });
    let shown = app.shown_stage(pipeline);
    for (index, stage) in pipeline.stages.iter().enumerate() {
        let mark = if shown.as_deref() == Some(stage.stage_id.as_str()) {
            theme.glyph("▸", ">")
        } else {
            " "
        };
        let (word, state) = match &stage.outcome {
            StageOutcome::Ran { result } => {
                let (word, state) = state_word(result);
                (format!("{}: {word}", result.header.objective_name), state)
            }
            StageOutcome::Failed { message, .. } => (format!("failed: {message}"), StateKind::Fail),
            StageOutcome::NotRun { reason } => (format!("not run: {reason}"), StateKind::Warn),
        };
        out.push(Line::from(vec![
            Span::raw(format!("{mark}{} {} ", index + 1, stage.stage_id)),
            Span::styled(word, theme.state(state)),
        ]));
        if let Some(transfer) = &stage.transfer_in {
            out.push(Line::from(Span::styled(
                format!(
                    "   from {}{}; latent seed {}",
                    transfer.source_stage,
                    if transfer.continued_from_unconverged {
                        " (continued from an unconverged point)"
                    } else {
                        ""
                    },
                    transfer.latent_seed
                ),
                theme.dim(),
            )));
        }
    }
    out.push(Line::from(Span::styled(
        "`stage NAME|next|prev` shows a stage's own result below",
        theme.dim(),
    )));
    if let Some(result) = shown
        .as_deref()
        .and_then(|id| crate::open::stage_of(pipeline, id))
    {
        stage_lines(out, result, None, app);
    }
}

/// The inspector's few lines for an artifact that holds a stage's or a pipeline's result: what
/// it is and how it ended. The page itself is the main panel's (`plot result`).
/// A predictive check's summary as a page: what the document says of itself, its strata with
/// their counts, the figures its command draws and the document's own notes.
pub fn check_lines(out: &mut Vec<Line<'static>>, check: &crate::check::CheckDocument, app: &App) {
    let theme = &app.theme;
    out.push(heading(&check.kind, theme));
    for (key, value) in check.facts() {
        out.push(kv(&key, value, 22, theme));
    }
    // A registered contract's lists of records, each as a table of the records' own fields.
    for section in check.sections() {
        out.push(heading(&section.title, theme));
        let width = |column: usize| {
            section
                .rows
                .iter()
                .map(|row| super::display_width(&row[column]).min(CELL))
                .max()
                .unwrap_or(0)
                .max(section.header[column].len().min(CELL))
        };
        let widths: Vec<usize> = (0..section.header.len()).map(width).collect();
        // A column whose every value reads as a number is set to the right.
        let numeric: Vec<bool> = (0..section.header.len())
            .map(|c| {
                section
                    .rows
                    .iter()
                    .all(|row| row[c].is_empty() || row[c].parse::<f64>().is_ok())
            })
            .collect();
        let row = |cells: &[String]| {
            cells
                .iter()
                .enumerate()
                .map(|(c, cell)| {
                    let cell = super::clip_middle(cell, CELL, theme);
                    if numeric[c] {
                        format!("{cell:>w$}", w = widths[c])
                    } else {
                        format!("{cell:<w$}", w = widths[c])
                    }
                })
                .collect::<Vec<_>>()
                .join("  ")
                .trim_end()
                .to_string()
        };
        if section.header.is_empty() {
            out.push(Line::from(Span::styled(
                "its records hold no scalar field",
                theme.dim(),
            )));
        } else {
            out.push(Line::from(Span::styled(row(&section.header), theme.dim())));
            for cells in &section.rows {
                out.push(Line::from(row(cells)));
            }
        }
        if section.more > 0 {
            out.push(Line::from(Span::styled(
                format!("{} more not shown here; the file has them", section.more),
                theme.dim(),
            )));
        }
        if !section.nested.is_empty() {
            out.push(Line::from(Span::styled(
                format!(
                    "not shown (nested or past six columns): {}",
                    section.nested.join(", ")
                ),
                theme.dim(),
            )));
        }
    }
    let strata = check.strata();
    if !strata.is_empty() {
        out.push(heading("Strata", theme));
        let header = [
            "stratum",
            "bins",
            "records",
            "censored",
            "no simulated value",
        ];
        let width = |column: usize| {
            strata
                .iter()
                .map(|row| super::display_width(&row[column]))
                .max()
                .unwrap_or(0)
                .max(header[column].len())
        };
        let row = |cells: [&str; 5]| {
            format!(
                "{:<w0$}  {:>w1$}  {:>w2$}  {:>w3$}  {}",
                cells[0],
                cells[1],
                cells[2],
                cells[3],
                cells[4],
                w0 = width(0),
                w1 = width(1),
                w2 = width(2),
                w3 = width(3),
            )
            .trim_end()
            .to_string()
        };
        out.push(Line::from(Span::styled(row(header), theme.dim())));
        for cells in &strata {
            out.push(Line::from(row([
                &cells[0], &cells[1], &cells[2], &cells[3], &cells[4],
            ])));
        }
    }
    if !check.figures.is_empty() {
        out.push(heading("Figures (`check NAME`, `plot document`)", theme));
    }
    let shown = app.shown_check(check);
    for (index, (name, figure)) in check.figures.iter().enumerate() {
        let mark = if index == shown {
            theme.glyph("▸ ", "> ")
        } else {
            "  "
        };
        out.push(match figure {
            Ok(figure) => Line::from(format!(
                "{mark}{name}: {} ({} panel{})",
                figure.title,
                figure.panels().len(),
                if figure.panels().len() == 1 { "" } else { "s" }
            )),
            // A view the builder does not draw is listed with its reason.
            Err(reason) => Line::from(Span::styled(
                format!("{mark}{name}: not drawn: {reason}"),
                theme.state(StateKind::Warn),
            )),
        });
    }
    let notes = check.notes();
    if !notes.is_empty() {
        out.push(heading("Notes", theme));
        for note in notes {
            out.push(Line::from(note));
        }
    }
}

/// What a figure file says of itself.
pub fn figure_lines(
    out: &mut Vec<Line<'static>>,
    figure: &mantra_api::plot::Figure,
    theme: &crate::theme::Theme,
) {
    out.push(heading("Figure", theme));
    out.push(kv("title", figure.title.clone(), KEY, theme));
    out.push(kv("schema", figure.schema_version.clone(), KEY, theme));
    if let Some(analysis) = &figure.analysis {
        out.push(kv("analysis", analysis.clone(), KEY, theme));
    }
    out.push(kv("layers", figure.layers.len().to_string(), KEY, theme));
    out.push(kv("panels", figure.panels().len().to_string(), KEY, theme));
    for (key, value) in [
        ("model", &figure.provenance.model_id),
        ("model hash", &figure.provenance.model_semantic_hash),
        ("events", &figure.provenance.events_fingerprint),
        ("bundle", &figure.provenance.bundle_id),
    ] {
        if let Some(value) = value {
            out.push(kv(key, value.clone(), KEY, theme));
        }
    }
    if !figure.notes.is_empty() {
        out.push(heading("Notes", theme));
        for note in &figure.notes {
            out.push(Line::from(note.clone()));
        }
    }
}

pub fn summary_lines(out: &mut Vec<Line<'static>>, entry: &Opened, app: &App) {
    let theme = &app.theme;
    if let Some(check) = entry.check() {
        out.push(heading(&check.kind, theme));
        for (key, value) in check.facts().into_iter().take(12) {
            out.push(kv(&key, value, KEY, theme));
        }
        let shown = app.shown_check(check);
        if let Some((name, _)) = check.figures.get(shown) {
            out.push(kv(
                "figure",
                format!(
                    "{name} ({} of {}; `check next`)",
                    shown + 1,
                    check.figures.len()
                ),
                KEY,
                theme,
            ));
        }
        out.push(Line::from(Span::styled(
            if check.contract.is_some() {
                "`plot result` is the document's page: every field, its tables and notes"
            } else {
                "`plot result` lists its strata, figures and notes"
            },
            theme.dim(),
        )));
    }
    if let Some(figure) = entry.figure() {
        figure_lines(out, figure, theme);
    }
    if let Some(pipeline) = entry.pipeline() {
        out.push(heading("Pipeline", theme));
        out.push(kv(
            "stages",
            format!(
                "{} ran, {} failed, {} not run of {}",
                pipeline.ran, pipeline.failed, pipeline.not_run, pipeline.planned
            ),
            KEY,
            theme,
        ));
        out.push(kv(
            "authoritative",
            pipeline
                .authoritative_stage
                .clone()
                .unwrap_or_else(|| "none".into()),
            KEY,
            theme,
        ));
    }
    if let Some(result) = entry.stage_result() {
        out.push(heading("Stage result", theme));
        out.push(kv(
            "objective",
            result.header.objective_name.clone(),
            KEY,
            theme,
        ));
        out.push(kv(
            "kind",
            kind_word(result.payload.kind()).to_string(),
            KEY,
            theme,
        ));
        let (word, state) = state_word(result);
        out.push(kv_styled(
            "state",
            theme.state_span(state, &word),
            KEY,
            theme,
        ));
    }
    // Why a fit's views have nothing to read in it, in the words every such reader uses.
    if let Opened::Bundle(bundle) = entry {
        if let Some(stage) = &bundle.stage {
            out.push(Line::from(Span::styled(stage.reading.clone(), theme.dim())));
        }
    }
    if entry.pipeline().is_some() || entry.stage_result().is_some() {
        out.push(Line::from(Span::styled(
            "`plot result` shows its page",
            theme.dim(),
        )));
    }
}

/// The result page in the main panel.
pub fn render(frame: &mut Frame, area: Rect, app: &App) {
    let theme = &app.theme;
    let mut lines = Vec::new();
    let mut context = None;
    if let Some(entry) = app.selected_entry() {
        if let Some(pipeline) = entry.pipeline() {
            context = Some(format!("pipeline, {} stages", pipeline.planned));
            pipeline_lines(&mut lines, pipeline, app);
        } else if let Some(check) = entry.check() {
            context = Some(match check.figures.len() {
                0 => check.schema.clone(),
                1 => "1 figure".to_string(),
                n => format!("{n} figures"),
            });
            check_lines(&mut lines, check, app);
        } else if let Some(result) = entry.stage_result() {
            context = Some(kind_word(result.payload.kind()).to_string());
            let reading = match entry {
                Opened::Bundle(b) => b.stage.as_ref().map(|s| s.reading.as_str()),
                _ => None,
            };
            stage_lines(&mut lines, result, reading, app);
        }
    }
    if lines.is_empty() {
        lines.push(Line::from(Span::styled(
            "no stage or pipeline result in the selected artifact",
            theme.dim(),
        )));
    }
    let block = super::panel_fit(
        "result",
        context,
        app.focus == Focus::Plot,
        theme,
        area.width,
    );
    super::render_page(frame, area, block, lines, app);
}
