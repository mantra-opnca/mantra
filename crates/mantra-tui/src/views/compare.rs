//! The comparison workspace (issue #290, Stage 3 of `mantra ui`): the strip under the
//! comparison plots (the estimates side by side, the spectra, the subjects' terms) and the
//! inspector's comparison section: the selected runs, the compatibility checklist with the
//! values each check compared, the `INCOMPATIBLE FOR DIRECT COMPARISON` box naming the reasons,
//! the assumptions, the subject counts with failed subjects retained, and the qualification of
//! each run's uncertainty from its metric spectrum. Every number is the comparison record's.

use super::{clip, fmt_num, heading, kv, kv_styled, short_hash};
use crate::app::{App, CompareView, Focus, MainView};
use crate::theme::{kind_of_status, StateKind};
use mantra_api::project::comparison::{
    CandidateResult, CheckRule, RankingVerdict, Standing, SubjectStatus, UncertaintyVerdict,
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
    /// What the row is of (a parameter, an eigenvalue's index, a subject), for a search.
    pub label: String,
    pub cells: Vec<Cell<'static>>,
}

fn opt(value: Option<f64>) -> String {
    value.map(fmt_num).unwrap_or_else(|| "—".into())
}

fn percent(value: f64, base: f64) -> Option<f64> {
    (base != 0.0 && base.is_finite() && value.is_finite())
        .then(|| 100.0 * (value - base) / base.abs())
}

pub use mantra_api::plot::project_comparison::{subject_rows, SubjectRow};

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
            // Names and values whole: the standard deviations and RSEs are in the selected
            // row's line under the table, which has the room for them.
            let dash = || theme.glyph("—", "-").to_string();
            let mut texts: Vec<[String; 5]> = Vec::new();
            for parameter in &reference.parameters {
                let other =
                    candidate.and_then(|c| c.parameters.iter().find(|p| p.id == parameter.id));
                let delta = other.and_then(|o| percent(o.estimate, parameter.estimate));
                texts.push([
                    app.shown(&parameter.id),
                    fmt_num(parameter.estimate),
                    opt(other.map(|o| o.estimate)),
                    opt(other.map(|o| o.estimate - parameter.estimate)),
                    delta.map(|d| format!("{d:+.1}")).unwrap_or_else(dash),
                ]);
            }
            if let Some(candidate) = candidate {
                for parameter in candidate
                    .parameters
                    .iter()
                    .filter(|p| !reference.parameters.iter().any(|r| r.id == p.id))
                {
                    texts.push([
                        app.shown(&parameter.id),
                        dash(),
                        fmt_num(parameter.estimate),
                        dash(),
                        dash(),
                    ]);
                }
            }
            let header = [
                "parameter".to_string(),
                "A estimate".to_string(),
                format!("{letter} estimate"),
                format!("{letter}−A"),
                format!("{letter}−A %"),
            ];
            // Every column as wide as what it holds, the numbers set to the right: the name
            // column has what is left, so a covariance cell's name is cut last.
            let widths: Vec<Constraint> = (0..5)
                .map(|column| {
                    let width = texts
                        .iter()
                        .map(|row| super::display_width(&row[column]))
                        .max()
                        .unwrap_or(0)
                        .max(super::display_width(&header[column]));
                    if column == 0 {
                        Constraint::Min(12)
                    } else {
                        Constraint::Length(width as u16)
                    }
                })
                .collect();
            let rows = texts
                .into_iter()
                .map(|row| CompareRow {
                    subject: None,
                    label: row[0].clone(),
                    cells: row
                        .into_iter()
                        .enumerate()
                        .map(|(column, text)| {
                            if column == 0 {
                                Cell::from(text)
                            } else {
                                Cell::from(Line::from(text).right_aligned())
                            }
                        })
                        .collect(),
                })
                .collect();
            (header.to_vec(), widths, rows)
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
                    label: i.to_string(),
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
                        label: subject.clone(),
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
            "{} vs A: {} ({} of {}) b/B",
            state.candidate_letter(),
            state
                .candidate_result()
                .map(|c| c.attempt_id.as_str())
                .unwrap_or("none"),
            state.candidate.max(1),
            state.compared_candidates()
        )
    });
    let block = super::panel_fit(title, context, focused, theme, area.width);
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
    // The estimates' name column has what the numbers leave: a name longer than that keeps
    // both its ends, the end being what tells one covariance cell from another.
    let estimates = matches!(app.view, MainView::Compare(CompareView::Estimates));
    let name_room = (area.width as usize).saturating_sub(
        4 + widths
            .iter()
            .skip(1)
            .map(|width| match width {
                Constraint::Length(n) => *n as usize + 1,
                _ => 1,
            })
            .sum::<usize>(),
    );
    let table_rows: Vec<Row> = rows
        .into_iter()
        .skip(start)
        .take(end - start)
        .map(|mut r| {
            if estimates && !r.cells.is_empty() {
                r.cells[0] = Cell::from(super::clip_middle(&r.label, name_room.max(12), theme));
            }
            Row::new(r.cells)
        })
        .collect();
    let header: Vec<Cell> = header
        .into_iter()
        .enumerate()
        .map(|(column, text)| {
            if estimates && column > 0 {
                Cell::from(Line::from(text).right_aligned())
            } else {
                Cell::from(text)
            }
        })
        .collect();
    // The selected row in full where the table cuts it.
    let block = match estimate_detail(app) {
        Some(detail) => block.title_bottom(Line::from(Span::styled(
            format!(" {} ", clip(&detail, area.width.saturating_sub(4) as usize)),
            theme.accent(),
        ))),
        None => block,
    };
    let table = Table::new(table_rows, widths)
        .header(Row::new(header).style(theme.dim()))
        .block(block)
        .column_spacing(1)
        .highlight_symbol(theme.glyph("▸ ", "> "))
        .row_highlight_style(if focused {
            theme.accent().add_modifier(Modifier::REVERSED)
        } else {
            theme.accent()
        });
    app.regions.strip_rows.set(crate::app::RowSpan {
        y: area.y + 2,
        first: start,
        count: end - start,
    });
    let mut state = TableState::default().with_selected(Some(cursor - start));
    frame.render_stateful_widget(table, area, &mut state);
}

/// The selected estimate in full: its name and kind, each run's estimate with its standard
/// deviation and RSE, and the difference in the reference's standard deviations.
pub fn estimate_detail(app: &App) -> Option<String> {
    let state = app.comparison.as_ref()?;
    if app.view != MainView::Compare(CompareView::Estimates) {
        return None;
    }
    let reference = &state.comparison.results[0];
    let candidate = state.candidate_result();
    let letter = state.candidate_letter();
    let mut ids: Vec<&str> = reference.parameters.iter().map(|p| p.id.as_str()).collect();
    if let Some(candidate) = candidate {
        ids.extend(
            candidate
                .parameters
                .iter()
                .filter(|p| !reference.parameters.iter().any(|r| r.id == p.id))
                .map(|p| p.id.as_str()),
        );
    }
    let id = *ids.get(app.events_cursor.min(ids.len().checked_sub(1)?))?;
    let a = reference.parameters.iter().find(|p| p.id == id);
    let b = candidate.and_then(|c| c.parameters.iter().find(|p| p.id == id));
    let one = |p: Option<&mantra_api::project::comparison::ParameterEstimate>| match p {
        Some(p) => format!(
            "{}{}{}",
            precise(p.estimate),
            p.standard_deviation
                .map(|sd| format!(" sd {}", fmt_num(sd)))
                .unwrap_or_default(),
            p.rse_percent
                .map(|r| format!(" ({}%)", fmt_num(r)))
                .unwrap_or_default()
        ),
        None => "—".into(),
    };
    let kind = a.or(b).map(|p| short_kind(&p.kind)).unwrap_or_default();
    let in_sd = match (a, b) {
        (Some(a), Some(b)) => a
            .standard_deviation
            .filter(|sd| *sd > 0.0)
            .map(|sd| format!(", {:+.2} A sd", (b.estimate - a.estimate) / sd))
            .unwrap_or_default(),
        _ => String::new(),
    };
    Some(format!(
        "{} ({kind}): A {} {} {letter} {}{in_sd}",
        app.shown(id),
        one(a),
        app.theme.glyph("·", "-"),
        one(b)
    ))
}

/// Six significant figures: more than the table's four decimals, short enough for one line.
fn precise(value: f64) -> String {
    let magnitude = value.abs();
    if !value.is_finite() || magnitude == 0.0 {
        return fmt_num(value);
    }
    if !(1e-3..1e6).contains(&magnitude) {
        return format!("{value:.5e}");
    }
    // Five decimals at one, one fewer per power of ten above it, one more per power below.
    let (mut scaled, mut decimals) = (magnitude, 5_i32);
    while scaled >= 10.0 {
        scaled /= 10.0;
        decimals -= 1;
    }
    while scaled < 1.0 {
        scaled *= 10.0;
        decimals += 1;
    }
    let decimals = decimals.max(0) as usize;
    format!("{value:.decimals$}")
}

pub fn verdict_word(ranking: &RankingVerdict) -> &'static str {
    match ranking {
        RankingVerdict::Commensurate => "commensurate",
        RankingVerdict::Incompatible { .. } => "incompatible",
    }
}

pub fn uncertainty_word(verdict: &UncertaintyVerdict) -> &'static str {
    match verdict {
        UncertaintyVerdict::Commensurate => "commensurate",
        UncertaintyVerdict::Incompatible { .. } => "incompatible",
        UncertaintyVerdict::Unavailable { .. } => "unavailable",
    }
}

/// The inspector's comparison section.
/// A parameter's kind in a word the table has room for.
fn short_kind(kind: &str) -> String {
    match kind {
        k if k.starts_with("fixed") => "fixed".into(),
        k if k.starts_with("omega") => "omega".into(),
        k if k.starts_with("residual") => "residual".into(),
        k => k.chars().take(8).collect(),
    }
}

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
    // Which way every difference reads, and what the run list's selection is to this pair:
    // moving over the runs never changes the pair.
    out.push(kv(
        "differences",
        format!(
            "{letter} {} A (the candidate less the reference)",
            theme.glyph("−", "-")
        ),
        KEY,
        theme,
    ));
    if let Some(entry) = app.selected_entry() {
        let role = match entry.project_run() {
            Some((_, attempt)) => state.role_of(attempt),
            None => "not a project run".to_string(),
        };
        out.push(kv(
            "selected run",
            format!("{}: {role}", entry.name()),
            KEY,
            theme,
        ));
    }
    // Commensurate is about definitions, never convergence: a run that did not converge is
    // named on the same line, so the check mark is not read as "fine".
    let unconverged: Vec<&str> = [("A", Some(reference)), (letter.as_str(), candidate)]
        .into_iter()
        .filter_map(|(l, r)| r.filter(|r| !r.converged).map(|_| l))
        .collect();
    let caveat = |word: &str| -> Vec<Span<'static>> {
        let mut spans = vec![theme.state_span(kind_of_status(word), word)];
        if word == "commensurate" && !unconverged.is_empty() {
            spans.push(Span::styled(
                format!(
                    "  {} but {} did not converge",
                    theme.glyph("△", "!"),
                    unconverged.join(" and ")
                ),
                theme.state(StateKind::Warn),
            ));
        }
        spans
    };
    let ranking = verdict_word(&comparison.ranking);
    let mut line = vec![Span::styled(format!("{:<KEY$} ", "ranking"), theme.dim())];
    line.extend(caveat(ranking));
    out.push(Line::from(line));
    let uncertainty = uncertainty_word(&comparison.uncertainty);
    let mut line = vec![Span::styled(
        format!("{:<KEY$} ", "uncertainty"),
        theme.dim(),
    )];
    line.extend(caveat(uncertainty));
    out.push(Line::from(line));
    out.push(Line::from(Span::styled(
        "commensurate: same data cut, objective, likelihood and definitions; it says nothing of convergence",
        theme.dim(),
    )));
    for (letter, result) in [("A", Some(reference)), (letter.as_str(), candidate)] {
        if let Some(result) = result {
            let word = if result.converged {
                "converged"
            } else {
                "not converged"
            };
            out.push(kv_styled(
                &format!("{letter} fit"),
                theme.state_span(kind_of_status(word), word),
                KEY,
                theme,
            ));
        }
    }
    if candidate.is_some_and(|c| !c.converged) || !reference.converged {
        out.push(Line::from(Span::styled(
            "a fit that did not converge is compared as it stopped; weigh its estimates with that",
            theme.state(crate::theme::StateKind::Warn),
        )));
    }
    // The counts include the reference: it is the first run compared.
    let others = comparison.counts.candidates.saturating_sub(1);
    out.push(kv(
        "runs",
        format!(
            "{} (A and {others} candidate{}): {} compared, {} failed, {} indeterminate",
            comparison.counts.candidates,
            if others == 1 { "" } else { "s" },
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
            None => "not recorded yet".into(),
        },
        KEY,
        theme,
    ));
    match (&state.decided, &state.decided_detail) {
        (Some(id), detail) => {
            out.push(kv_styled(
                "decision",
                Span::styled(
                    format!(
                        "{} (recorded){}",
                        short_hash(id),
                        detail
                            .as_ref()
                            .map(|(outcome, _)| format!(": {outcome}"))
                            .unwrap_or_default()
                    ),
                    theme.state(StateKind::Ok),
                ),
                KEY,
                theme,
            ));
            if let Some((_, rationale)) = detail {
                out.push(kv("because", rationale.clone(), KEY, theme));
            }
            out.push(kv(
                "in",
                state
                    .project
                    .join("manifests/decisions")
                    .display()
                    .to_string(),
                KEY,
                theme,
            ));
        }
        (None, _) => out.push(Line::from(Span::styled(
            format!(
                "`decide A|{letter}|indeterminate RATIONALE` records a verdict (and the comparison with it); `compare save [NAME]` records the comparison alone"
            ),
            theme.dim(),
        ))),
    }
    let earlier = std::fs::read_dir(state.project.join("manifests/decisions"))
        .map(|entries| entries.flatten().count())
        .unwrap_or(0)
        .saturating_sub(usize::from(state.decided.is_some()));
    if earlier > 0 {
        out.push(kv(
            "earlier",
            format!(
                "{earlier} earlier decision(s) in this project; `project ls --project {} --kind decisions` lists them",
                state.project.display()
            ),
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
                // A report is qualified only for a converged fit whose metric has full rank:
                // name the reason that applies, never the metric's outcome as if it were one.
                let word = if s.qualified {
                    "qualified".to_string()
                } else if !result.converged {
                    format!(
                        "not qualified: the fit did not converge (metric {})",
                        s.outcome.replace('_', " ")
                    )
                } else if s.outcome == "positive_definite" {
                    "not qualified (metric positive definite; the run's uncertainty report names why)".to_string()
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
