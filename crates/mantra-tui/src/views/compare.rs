//! The comparison workspace (issue #290, Stage 3 of `mantra ui`): the strip under the
//! comparison plots (the estimates side by side, the spectra, the subjects' terms) and the
//! inspector's comparison section: the selected runs, the compatibility checklist with the
//! values each check compared, the `INCOMPATIBLE FOR DIRECT COMPARISON` box naming the reasons,
//! the assumptions, the subject counts with failed subjects retained, and the qualification of
//! each run's uncertainty from its metric spectrum. Every number is the comparison record's.

use super::{clip, fmt_num, heading, kv, kv_styled, panel, short_hash};
use crate::app::{App, CompareView, Focus, MainView};
use crate::theme::{kind_of_status, StateKind};
use mantra_api::project::comparison::{
    CandidateResult, CheckRule, Comparison, RankingVerdict, Standing, SubjectStatus,
    UncertaintyVerdict,
};
use ratatui::layout::{Constraint, Rect};
use ratatui::style::Modifier;
use ratatui::text::{Line, Span};
use ratatui::widgets::{Cell, Paragraph, Row, Table, TableState};
use ratatui::Frame;

const KEY: usize = 14;

/// One row of the strip, with the subject it names where it names one.
pub struct CompareRow {
    pub subject: Option<String>,
    pub cells: Vec<Cell<'static>>,
}

fn opt(value: Option<f64>) -> String {
    value.map(fmt_num).unwrap_or_else(|| "—".into())
}

fn percent(value: f64, base: f64) -> Option<f64> {
    (base != 0.0 && base.is_finite() && value.is_finite())
        .then(|| 100.0 * (value - base) / base.abs())
}

/// A subject's row: its id, the reference's term, the candidate's term, the difference and
/// the row's standing in words.
pub type SubjectRow = (String, Option<f64>, Option<f64>, Option<f64>, String);

/// The subjects' rows in the plot's order: by the size of the difference, the compared
/// subjects first, then the failed and observation-less ones by name.
/// A comparison's group differences (issue #316) are its rows by unit, in the same strip.
pub fn subject_rows(comparison: &Comparison, candidate: &str, letter: char) -> Vec<SubjectRow> {
    type Unit<'a> = (
        &'a str,
        Option<f64>,
        &'a SubjectStatus,
        &'a std::collections::BTreeMap<
            String,
            mantra_api::project::comparison::SubjectCandidateTerm,
        >,
    );
    let units: Vec<Unit<'_>> = match (
        &comparison.subject_differences,
        &comparison.group_differences,
    ) {
        (Some(differences), _) => differences
            .rows
            .iter()
            .map(|row| {
                (
                    row.subject.as_str(),
                    row.reference_term,
                    &row.reference_status,
                    &row.candidates,
                )
            })
            .collect(),
        (None, Some(differences)) => differences
            .rows
            .iter()
            .map(|row| {
                (
                    row.unit.as_str(),
                    row.reference_term,
                    &row.reference_status,
                    &row.candidates,
                )
            })
            .collect(),
        (None, None) => return Vec::new(),
    };
    let mut rows: Vec<SubjectRow> = units
        .into_iter()
        .map(|(unit, reference_term, reference_status, candidates)| {
            let term = candidates.get(candidate);
            let status = match (reference_status, term.map(|t| &t.status)) {
                (SubjectStatus::Evaluated, Some(SubjectStatus::Evaluated)) => "compared".into(),
                (reference, candidate) => {
                    let mut words = Vec::new();
                    if reference != &SubjectStatus::Evaluated {
                        words.push(format!("A {}", reference.word()));
                    }
                    match candidate {
                        Some(status) if *status != SubjectStatus::Evaluated => {
                            words.push(format!("{letter} {}", status.word()))
                        }
                        None => words.push(format!("{letter} not evaluated")),
                        _ => {}
                    }
                    words.join(", ")
                }
            };
            (
                unit.to_string(),
                reference_term,
                term.and_then(|t| t.term),
                term.and_then(|t| t.difference),
                status,
            )
        })
        .collect();
    rows.sort_by(|a, b| match (a.3, b.3) {
        (Some(x), Some(y)) => y
            .abs()
            .partial_cmp(&x.abs())
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| a.0.cmp(&b.0)),
        (Some(_), None) => std::cmp::Ordering::Less,
        (None, Some(_)) => std::cmp::Ordering::Greater,
        (None, None) => a.0.cmp(&b.0),
    });
    rows
}

/// The header, the column widths and the rows of the strip for the view shown.
pub fn rows(app: &App) -> (Vec<String>, Vec<Constraint>, Vec<CompareRow>) {
    let theme = &app.theme;
    let Some(state) = &app.comparison else {
        return (Vec::new(), Vec::new(), Vec::new());
    };
    let MainView::Compare(view) = app.view else {
        return (Vec::new(), Vec::new(), Vec::new());
    };
    let comparison = &state.comparison;
    let reference = &comparison.results[0];
    let candidate = state.candidate_result();
    let letter = state.candidate_letter();
    match view {
        CompareView::Estimates => {
            let mut rows = Vec::new();
            for parameter in &reference.parameters {
                let other =
                    candidate.and_then(|c| c.parameters.iter().find(|p| p.id == parameter.id));
                let delta = other.and_then(|o| percent(o.estimate, parameter.estimate));
                rows.push(CompareRow {
                    subject: None,
                    cells: vec![
                        Cell::from(clip(&app.shown(&parameter.id), 30)),
                        Cell::from(Span::styled(parameter.kind.clone(), theme.dim())),
                        Cell::from(fmt_num(parameter.estimate)),
                        Cell::from(opt(parameter.standard_deviation)),
                        Cell::from(opt(parameter.rse_percent)),
                        Cell::from(opt(other.map(|o| o.estimate))),
                        Cell::from(opt(other.and_then(|o| o.standard_deviation))),
                        Cell::from(opt(other.and_then(|o| o.rse_percent))),
                        Cell::from(match delta {
                            Some(d) => format!("{d:+.1}"),
                            None => "—".into(),
                        }),
                    ],
                });
            }
            if let Some(candidate) = candidate {
                for parameter in candidate
                    .parameters
                    .iter()
                    .filter(|p| !reference.parameters.iter().any(|r| r.id == p.id))
                {
                    rows.push(CompareRow {
                        subject: None,
                        cells: vec![
                            Cell::from(clip(&app.shown(&parameter.id), 30)),
                            Cell::from(Span::styled(parameter.kind.clone(), theme.dim())),
                            Cell::from("—"),
                            Cell::from("—"),
                            Cell::from("—"),
                            Cell::from(fmt_num(parameter.estimate)),
                            Cell::from(opt(parameter.standard_deviation)),
                            Cell::from(opt(parameter.rse_percent)),
                            Cell::from("—"),
                        ],
                    });
                }
            }
            (
                vec![
                    "parameter".into(),
                    "kind".into(),
                    "A estimate".into(),
                    "A sd".into(),
                    "A rse%".into(),
                    format!("{letter} estimate"),
                    format!("{letter} sd"),
                    format!("{letter} rse%"),
                    format!("{letter}−A %"),
                ],
                vec![
                    Constraint::Min(14),
                    Constraint::Length(16),
                    Constraint::Length(11),
                    Constraint::Length(10),
                    Constraint::Length(7),
                    Constraint::Length(11),
                    Constraint::Length(10),
                    Constraint::Length(7),
                    Constraint::Length(8),
                ],
                rows,
            )
        }
        CompareView::Spectrum => {
            let sorted = |result: &CandidateResult| -> Vec<(f64, f64)> {
                result
                    .spectrum
                    .as_ref()
                    .map(|s| {
                        let mut values: Vec<f64> = s.eigenvalues.clone();
                        values
                            .sort_by(|a, b| b.partial_cmp(a).unwrap_or(std::cmp::Ordering::Equal));
                        values.into_iter().map(|v| (v, s.rank_tolerance)).collect()
                    })
                    .unwrap_or_default()
            };
            let a = sorted(reference);
            let b = candidate.map(sorted).unwrap_or_default();
            let cutoff = |pair: Option<&(f64, f64)>| -> Cell<'static> {
                match pair {
                    Some((value, tolerance)) if *value <= *tolerance => {
                        Cell::from(Span::styled("at or below", theme.state(StateKind::Warn)))
                    }
                    Some(_) => Cell::from("above"),
                    None => Cell::from("—"),
                }
            };
            let rows = (0..a.len().max(b.len()))
                .map(|i| CompareRow {
                    subject: None,
                    cells: vec![
                        Cell::from(i.to_string()),
                        Cell::from(opt(a.get(i).map(|p| p.0))),
                        cutoff(a.get(i)),
                        Cell::from(opt(b.get(i).map(|p| p.0))),
                        cutoff(b.get(i)),
                    ],
                })
                .collect();
            (
                vec![
                    "index".into(),
                    "A eigenvalue".into(),
                    "A cutoff".into(),
                    format!("{letter} eigenvalue"),
                    format!("{letter} cutoff"),
                ],
                vec![
                    Constraint::Length(6),
                    Constraint::Length(14),
                    Constraint::Length(12),
                    Constraint::Length(14),
                    Constraint::Min(12),
                ],
                rows,
            )
        }
        CompareView::Subjects => {
            let Some(candidate) = candidate else {
                return (Vec::new(), Vec::new(), Vec::new());
            };
            let rows = subject_rows(comparison, &candidate.attempt_id, letter)
                .into_iter()
                .map(|(subject, a, b, delta, status)| {
                    let kind = if status == "compared" {
                        StateKind::Ok
                    } else if status.contains("failed") {
                        StateKind::Fail
                    } else {
                        StateKind::Warn
                    };
                    CompareRow {
                        subject: Some(subject.clone()),
                        cells: vec![
                            Cell::from(clip(&subject, 16)),
                            Cell::from(opt(a)),
                            Cell::from(opt(b)),
                            Cell::from(match delta {
                                Some(d) => format!("{d:+.4}"),
                                None => "—".into(),
                            }),
                            Cell::from(Span::styled(status, theme.state(kind))),
                        ],
                    }
                })
                .collect();
            (
                vec![
                    "subject".into(),
                    "A term".into(),
                    "A term".replacen('A', &letter.to_string(), 1),
                    format!("{letter}−A"),
                    "status".into(),
                ],
                vec![
                    Constraint::Length(16),
                    Constraint::Length(12),
                    Constraint::Length(12),
                    Constraint::Length(12),
                    Constraint::Min(10),
                ],
                rows,
            )
        }
    }
}

pub fn render(frame: &mut Frame, area: Rect, app: &App) {
    let theme = &app.theme;
    let focused = app.focus == Focus::Events;
    let (header, widths, rows) = rows(app);
    let title = match app.view {
        MainView::Compare(CompareView::Estimates) => "estimates side by side",
        MainView::Compare(CompareView::Spectrum) => "metric spectra",
        _ => "subject terms",
    };
    // The letter of the candidate the table shows, its position among the compared
    // candidates, and the keys that move to the next and the previous one.
    let context = app.comparison.as_ref().map(|state| {
        format!(
            "{} {} ({} of {}) b/B",
            state.candidate_letter(),
            state
                .candidate_result()
                .map(|c| c.attempt_id.as_str())
                .unwrap_or("none"),
            state.candidate.max(1),
            state.compared_candidates()
        )
    });
    let block = panel(title, context, focused, theme);
    if rows.is_empty() {
        let text = match &app.comparison {
            Some(state) if state.candidate_result().is_none() => {
                "no compared candidate: every candidate is failed or indeterminate"
            }
            Some(state)
                if matches!(
                    state.comparison.ranking,
                    RankingVerdict::Incompatible { .. }
                ) && app.view == MainView::Compare(CompareView::Subjects) =>
            {
                "no per-subject differences: the runs are incompatible for direct comparison"
            }
            _ => "no rows",
        };
        frame.render_widget(
            Paragraph::new(Line::from(Span::styled(text, theme.dim()))).block(block),
            area,
        );
        return;
    }
    let inner_rows = area.height.saturating_sub(3) as usize;
    let cursor = app.events_cursor.min(rows.len() - 1);
    let start = if inner_rows == 0 {
        cursor
    } else {
        cursor
            .saturating_sub(inner_rows / 2)
            .min(rows.len().saturating_sub(inner_rows))
    };
    let end = (start + inner_rows.max(1)).min(rows.len());
    let table_rows: Vec<Row> = rows
        .into_iter()
        .skip(start)
        .take(end - start)
        .map(|r| Row::new(r.cells))
        .collect();
    let table = Table::new(table_rows, widths)
        .header(Row::new(header).style(theme.dim()))
        .block(block)
        .column_spacing(1)
        .row_highlight_style(if focused {
            theme.accent().add_modifier(Modifier::REVERSED)
        } else {
            theme.accent()
        });
    let mut state = TableState::default().with_selected(Some(cursor - start));
    frame.render_stateful_widget(table, area, &mut state);
}

fn verdict_word(ranking: &RankingVerdict) -> &'static str {
    match ranking {
        RankingVerdict::Commensurate => "commensurate",
        RankingVerdict::Incompatible { .. } => "incompatible",
    }
}

fn uncertainty_word(verdict: &UncertaintyVerdict) -> &'static str {
    match verdict {
        UncertaintyVerdict::Commensurate => "commensurate",
        UncertaintyVerdict::Incompatible { .. } => "incompatible",
        UncertaintyVerdict::Unavailable { .. } => "unavailable",
    }
}

/// The inspector's comparison section.
pub fn inspector_lines(app: &App) -> Vec<Line<'static>> {
    let theme = &app.theme;
    let mut out: Vec<Line<'static>> = Vec::new();
    let Some(state) = &app.comparison else {
        return out;
    };
    let comparison = &state.comparison;
    let reference = &comparison.results[0];
    let candidate = state.candidate_result();
    let letter = state.candidate_letter().to_string();
    let check_glyph =
        |ok: bool| theme.glyph(if ok { "✓" } else { "✕" }, if ok { "+" } else { "x" });

    out.push(heading("Comparison", theme));
    out.push(kv("reference A", comparison.reference.clone(), KEY, theme));
    out.push(kv(
        &format!("candidate {letter}"),
        match candidate {
            Some(c) => format!(
                "{} ({} of {} compared; b/B cycle)",
                c.attempt_id,
                state.candidate.max(1),
                state.compared_candidates()
            ),
            None => "none compared".into(),
        },
        KEY,
        theme,
    ));
    let ranking = verdict_word(&comparison.ranking);
    out.push(kv_styled(
        "ranking",
        theme.state_span(kind_of_status(ranking), ranking),
        KEY,
        theme,
    ));
    let uncertainty = uncertainty_word(&comparison.uncertainty);
    out.push(kv_styled(
        "uncertainty",
        theme.state_span(kind_of_status(uncertainty), uncertainty),
        KEY,
        theme,
    ));
    out.push(kv(
        "candidates",
        format!(
            "{} ({} compared, {} failed, {} indeterminate)",
            comparison.counts.candidates,
            comparison.counts.compared,
            comparison.counts.failed,
            comparison.counts.indeterminate
        ),
        KEY,
        theme,
    ));
    out.push(kv(
        "record",
        match &state.recorded {
            Some(id) => format!("{} (recorded)", short_hash(id)),
            None => "not recorded: `compare save [NAME]`".into(),
        },
        KEY,
        theme,
    ));
    if let Some(id) = &state.decided {
        out.push(kv(
            "decision",
            format!("{} (recorded)", short_hash(id)),
            KEY,
            theme,
        ));
    }
    for listed in comparison
        .candidates
        .iter()
        .filter(|c| c.standing != Standing::Compared)
    {
        let (word, reason) = match &listed.standing {
            Standing::Failed { reason } | Standing::Indeterminate { reason } => {
                (listed.standing.word(), reason.as_str())
            }
            Standing::Compared => ("compared", ""),
        };
        out.push(Line::from(vec![
            Span::raw("  "),
            theme.state_span(kind_of_status(word), word),
            Span::raw(format!(" {}: {reason}", listed.attempt_id)),
        ]));
    }

    if let RankingVerdict::Incompatible { reasons } = &comparison.ranking {
        out.push(Line::from(Span::styled(
            format!(
                "{} INCOMPATIBLE FOR DIRECT COMPARISON",
                theme.glyph("✕", "x")
            ),
            theme.state(StateKind::Fail).add_modifier(Modifier::BOLD),
        )));
        for reason in reasons {
            out.push(Line::from(Span::styled(
                format!("  {reason}"),
                theme.state(StateKind::Fail),
            )));
        }
        out.push(Line::from(Span::styled(
            "  objectives do not enter one ranking; no per-subject differences",
            theme.state(StateKind::Fail),
        )));
    }
    match &comparison.uncertainty {
        UncertaintyVerdict::Incompatible { reasons } => {
            out.push(Line::from(Span::styled(
                format!(
                    "{} estimates and uncertainty are not commensurate",
                    theme.glyph("△", "!")
                ),
                theme.state(StateKind::Warn),
            )));
            for reason in reasons {
                out.push(Line::from(Span::styled(
                    format!("  {reason}"),
                    theme.state(StateKind::Warn),
                )));
            }
        }
        UncertaintyVerdict::Unavailable { attempts } => {
            out.push(Line::from(Span::styled(
                format!(
                    "{} no uncertainty report for {}",
                    theme.glyph("△", "!"),
                    attempts.join(", ")
                ),
                theme.state(StateKind::Warn),
            )));
        }
        UncertaintyVerdict::Commensurate => {}
    }

    out.push(heading("Selected runs", theme));
    let mut runs: Vec<(&str, &CandidateResult)> = vec![("A", reference)];
    if let Some(c) = candidate {
        runs.push((letter.as_str(), c));
    }
    for (letter, result) in &runs {
        out.push(Line::from(Span::styled(
            format!("{letter} {}", result.attempt_id),
            theme.accent(),
        )));
        out.push(kv("objective", result.objective_name.clone(), KEY, theme));
        if let Some(q) = &result.quadrature {
            out.push(kv(
                "quadrature",
                format!(
                    "n = {}, grid factor {}",
                    q.nodes_per_dimension, q.grid_factor
                ),
                KEY,
                theme,
            ));
        }
        out.push(kv("value", fmt_num(result.objective), KEY, theme));
        let word = if result.converged {
            if result.stopped_at_noise_floor {
                "converged at the noise floor"
            } else {
                "converged"
            }
        } else {
            "not converged"
        };
        out.push(kv_styled(
            "convergence",
            theme.state_span(
                kind_of_status(if result.converged { "converged" } else { word }),
                word,
            ),
            KEY,
            theme,
        ));
        out.push(kv("optimizer", result.optimizer.clone(), KEY, theme));
    }

    out.push(heading("Compatibility", theme));
    let candidate_id = candidate.map(|c| c.attempt_id.as_str());
    for check in &comparison.checks {
        let holds_for_b = candidate_id
            .and_then(|id| check.candidates.get(id))
            .map(|value| match check.rule {
                CheckRule::ParameterCharts => check.holds,
                _ => *value == check.reference,
            })
            .unwrap_or(check.holds);
        let kind = if holds_for_b {
            StateKind::Ok
        } else {
            StateKind::Fail
        };
        out.push(Line::from(vec![
            Span::styled(format!("{} ", check_glyph(holds_for_b)), theme.state(kind)),
            Span::raw(format!(
                "{}{}",
                check.rule.word(),
                if holds_for_b { " same" } else { " differs" }
            )),
            Span::styled(
                format!(
                    "  gates {}",
                    check
                        .gates
                        .iter()
                        .map(|g| match g {
                            mantra_api::project::comparison::Gate::Ranking => "ranking",
                            mantra_api::project::comparison::Gate::Uncertainty => "uncertainty",
                        })
                        .collect::<Vec<_>>()
                        .join(", ")
                ),
                theme.dim(),
            ),
        ]));
        let show_values = !holds_for_b
            || matches!(
                check.rule,
                CheckRule::ObjectiveDeclaration | CheckRule::NumericalMode | CheckRule::DataCut
            );
        if show_values {
            out.push(Line::from(Span::styled(
                format!("    A: {}", clip(&check.reference, 160)),
                theme.dim(),
            )));
            if let Some(value) = candidate_id.and_then(|id| check.candidates.get(id)) {
                out.push(Line::from(Span::styled(
                    format!("    {letter}: {}", clip(value, 160)),
                    theme.dim(),
                )));
            }
        }
    }

    out.push(heading("Assumptions", theme));
    for (letter, result) in &runs {
        out.push(kv(
            &format!("{letter} objective"),
            result.settings.marginal_approximation.clone(),
            KEY,
            theme,
        ));
        out.push(kv(
            &format!("{letter} numerics"),
            format!(
                "{} mode; latent {}; metric {}{}",
                result.settings.numerical_mode,
                result.settings.latent_coordinates,
                result.settings.fixed_effect_metric,
                if result.settings.held {
                    "; held parameters"
                } else {
                    ""
                }
            ),
            KEY,
            theme,
        ));
        if let Some(audit) = &result.settings.saddle_audit {
            out.push(kv(
                &format!("{letter} saddle audit"),
                format!(
                    "{}{}",
                    audit.policy.label(),
                    audit
                        .metric
                        .as_ref()
                        .map(|metric| format!(" ({} metric)", metric.label()))
                        .unwrap_or_default()
                ),
                KEY,
                theme,
            ));
        }
        if let Some(s) = &result.spectrum {
            out.push(kv(&format!("{letter} chart"), s.chart.clone(), KEY, theme));
        }
    }

    if let Some(differences) = &comparison.group_differences {
        out.push(heading("Groups", theme));
        let totals = &differences.totals;
        out.push(kv("units", differences.partition.clone(), KEY, theme));
        out.push(kv("compared", totals.compared.to_string(), KEY, theme));
        out.push(kv_styled(
            "failed",
            Span::styled(
                format!("{} retained of {}", totals.failed_in_any, totals.units),
                theme.state(if totals.failed_in_any > 0 {
                    StateKind::Fail
                } else {
                    StateKind::Ok
                }),
            ),
            KEY,
            theme,
        ));
        out.push(kv(
            "no observations",
            totals.without_observations.to_string(),
            KEY,
            theme,
        ));
        out.push(kv(
            "term",
            format!("{} group term, {letter} − A", differences.objective_name),
            KEY,
            theme,
        ));
    }
    out.push(heading("Subjects", theme));
    match &comparison.subject_differences {
        Some(differences) => {
            let totals = &differences.totals;
            out.push(kv(
                "total",
                format!("{} subjects", totals.subjects),
                KEY,
                theme,
            ));
            out.push(kv("compared", totals.compared.to_string(), KEY, theme));
            out.push(kv_styled(
                "failed",
                Span::styled(
                    format!("{} retained of {}", totals.failed_in_any, totals.subjects),
                    theme.state(if totals.failed_in_any > 0 {
                        StateKind::Fail
                    } else {
                        StateKind::Ok
                    }),
                ),
                KEY,
                theme,
            ));
            out.push(kv(
                "no observations",
                totals.without_observations.to_string(),
                KEY,
                theme,
            ));
            out.push(kv(
                "term",
                format!("{} subject term, {letter} − A", differences.objective_name),
                KEY,
                theme,
            ));
        }
        None => {
            for (letter, result) in &runs {
                let failed = result
                    .subjects
                    .iter()
                    .filter(|s| matches!(s.status, SubjectStatus::Failed { .. }))
                    .count();
                out.push(kv(
                    &format!("{letter} subjects"),
                    format!("{}, {failed} failed", result.subjects.len()),
                    KEY,
                    theme,
                ));
            }
            out.push(Line::from(Span::styled(
                if comparison.group_differences.is_some() {
                    "  a group-level objective, so differences by group above"
                } else {
                    "  no common ranking, so no per-subject differences"
                },
                theme.dim(),
            )));
        }
    }

    out.push(heading("Qualification", theme));
    for (letter, result) in &runs {
        match &result.spectrum {
            Some(s) => {
                let word = if s.qualified {
                    "qualified".to_string()
                } else {
                    format!("not qualified: metric {}", s.outcome.replace('_', " "))
                };
                out.push(kv_styled(
                    &format!("{letter} report"),
                    theme.state_span(
                        kind_of_status(if s.qualified { "ok" } else { "not qualified" }),
                        &word,
                    ),
                    KEY,
                    theme,
                ));
                out.push(kv(
                    &format!("{letter} spectrum"),
                    format!(
                        "{} · rank {} of {} · null cutoff {:.2e}",
                        s.operator,
                        s.numerical_rank,
                        s.eigenvalues.len(),
                        s.rank_tolerance
                    ),
                    KEY,
                    theme,
                ));
            }
            None => out.push(kv(
                &format!("{letter} report"),
                "no uncertainty report",
                KEY,
                theme,
            )),
        }
        if let Some(audit) = &result.audit {
            out.push(Line::from(Span::styled(
                format!(
                    "{} {letter} audit: {}",
                    theme.glyph("△", "!"),
                    audit.message
                ),
                theme.state(StateKind::Warn),
            )));
            for flag in &audit.flagged {
                out.push(Line::from(Span::styled(
                    format!(
                        "    {}: {} (smallest prior-whitened eigenvalue {})",
                        flag.block,
                        flag.finding.replace('_', " "),
                        fmt_num(flag.smallest_prior_whitened_eigenvalue)
                    ),
                    theme.state(StateKind::Warn),
                )));
            }
        }
    }
    out
}
