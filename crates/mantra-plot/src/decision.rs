//! The candidates of a `pareto` decision report (issue #350): which regimens the archive keeps,
//! which others dominate, and what each decision gives.
//!
//! A pure reader. Every status, dominance relation and value is the report's own: nothing is
//! simulated, compared again or interpolated between candidates. A candidate has one status of a
//! fixed list ([`DecisionStatus`]). One with no value on a plotted axis is counted and named in the
//! notes, never drawn at a made-up place. A choice and a reference regimen are marks of their own
//! over the archive, because neither is part of it.

use crate::{
    builder, Column, ColumnRole, DataTable, EmptyPanels, Facet, FacetScales, FacetVariable, Figure,
    Geom, Layer, Mapping, Scale, SeriesRole,
};
use mantra_design::report::{CandidateResult, DecisionReport};
use mantra_design::CandidateStatus;

/// What became of a candidate, in the order the legend lists them.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DecisionStatus {
    Archive,
    Dominated,
    /// Repeats an earlier candidate within the declared tolerance.
    Duplicate,
    Infeasible,
    Failed,
}

impl DecisionStatus {
    pub const ALL: [Self; 5] = [
        Self::Archive,
        Self::Dominated,
        Self::Duplicate,
        Self::Infeasible,
        Self::Failed,
    ];

    pub fn name(self) -> &'static str {
        match self {
            Self::Archive => "nondominated",
            Self::Dominated => "dominated",
            Self::Duplicate => "repeats another candidate",
            Self::Infeasible => "violates a hard constraint",
            Self::Failed => "failed",
        }
    }
}

/// How the candidates are laid out.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DecisionView {
    /// Two objectives against each other.
    Objectives { x: String, y: String },
    /// Every objective against one decision coordinate, a panel each.
    Decisions { coordinate: String },
    /// A line per archive member across every objective, each scaled from 0 at its best to 1 at
    /// its worst value in the archive.
    Parallel,
}

fn status_of(report: &DecisionReport, candidate: &CandidateResult) -> DecisionStatus {
    let repeats = |search: &mantra_design::report::ParetoSearchResult| {
        search
            .duplicates
            .iter()
            .any(|d| d.candidate == candidate.index)
    };
    if candidate.status == CandidateStatus::Failed {
        DecisionStatus::Failed
    } else if !candidate.feasible {
        DecisionStatus::Infeasible
    } else if report.selection.front.contains(&candidate.index) {
        DecisionStatus::Archive
    } else if report.pareto_search.as_ref().is_some_and(repeats) {
        DecisionStatus::Duplicate
    } else {
        DecisionStatus::Dominated
    }
}

fn value_of(candidate: &CandidateResult, criterion: &str) -> Option<f64> {
    candidate
        .criteria
        .iter()
        .find(|c| c.id == criterion)
        .and_then(|c| c.value)
        .filter(|v| v.is_finite())
}

/// `dose`, or `dose[1]` for the second value of a banded decision.
fn split(coordinate: &str) -> Result<(&str, usize), String> {
    match coordinate.split_once('[') {
        None => Ok((coordinate, 0)),
        Some((decision, slot)) => slot
            .trim_end_matches(']')
            .parse()
            .map(|slot| (decision, slot))
            .map_err(|_| format!("`{coordinate}` is not `decision` or `decision[slot]`")),
    }
}

/// `dose 20.4, interval 12`.
fn regimen(candidate: &CandidateResult) -> String {
    candidate
        .assignment
        .iter()
        .map(|(id, values)| {
            let values: Vec<String> = values
                .iter()
                .map(|v| {
                    format!("{:.4}", v)
                        .trim_end_matches('0')
                        .trim_end_matches('.')
                        .into()
                })
                .collect();
            format!("{id} {}", values.join("/"))
        })
        .collect::<Vec<_>>()
        .join(", ")
}

/// One mark per candidate and panel.
struct Mark<'a> {
    candidate: &'a CandidateResult,
    panel: usize,
    x: f64,
    y: f64,
}

/// The figure of a report's candidates; a report of another combination has no archive, and is
/// refused by name.
pub fn decision_figure(
    title: &str,
    report: &DecisionReport,
    view: &DecisionView,
) -> Result<Figure, String> {
    let pareto = report.pareto.as_ref().ok_or(
        "the decision report has no nondominated set: this figure draws a request whose \
         `combination` is `pareto`",
    )?;
    let objectives: Vec<&str> = pareto
        .objectives
        .iter()
        .map(|o| o.criterion.as_str())
        .collect();
    let axis = |id: &str| -> Result<String, String> {
        pareto
            .objectives
            .iter()
            .find(|o| o.criterion == id)
            .map(|o| format!("{id} ({})", o.direction))
            .ok_or_else(|| {
                format!(
                    "the report has no objective `{id}` (it has {})",
                    objectives.join(", ")
                )
            })
    };
    let choice = report
        .pareto_search
        .as_ref()
        .and_then(|s| s.choice.as_ref());
    let reference = choice.and_then(|c| c.reference.as_ref());
    let chosen = choice
        .and_then(|c| c.selected)
        .and_then(|i| report.candidates.get(i));

    if *view == DecisionView::Parallel {
        return parallel(title, report, &objectives, chosen);
    }
    let marks = |candidate| -> Vec<Mark> {
        match view {
            DecisionView::Objectives { x, y } => value_of(candidate, x)
                .zip(value_of(candidate, y))
                .map(|(x, y)| Mark {
                    candidate,
                    panel: 0,
                    x,
                    y,
                })
                .into_iter()
                .collect(),
            DecisionView::Decisions { coordinate } => objectives
                .iter()
                .enumerate()
                .filter_map(|(panel, id)| {
                    let (decision, slot) = split(coordinate).ok()?;
                    Some(Mark {
                        candidate,
                        panel,
                        x: *candidate.assignment.get(decision)?.get(slot)?,
                        y: value_of(candidate, id)?,
                    })
                })
                .collect(),
            DecisionView::Parallel => Vec::new(),
        }
    };
    let mut figure = match view {
        DecisionView::Objectives { x, y } => {
            if x == y {
                return Err(format!("`{x}` is named for both axes"));
            }
            Figure::new(
                title,
                Scale::continuous(axis(x)?),
                Scale::continuous(axis(y)?),
            )
        }
        DecisionView::Decisions { coordinate } => {
            let (decision, slot) = split(coordinate)?;
            let declared = report
                .request
                .decisions
                .iter()
                .find(|d| d.id == decision)
                .filter(|_| {
                    report
                        .candidates
                        .iter()
                        .any(|c| c.assignment.get(decision).is_some_and(|v| slot < v.len()))
                })
                .ok_or_else(|| format!("the candidates have no decision `{coordinate}`"))?;
            let label = format!("{coordinate} ({})", declared.unit);
            let mut figure =
                Figure::new(title, Scale::continuous(label), Scale::continuous("value"));
            figure.facet = Some(Facet::Wrap {
                variables: vec![FacetVariable {
                    column: "objective".into(),
                    label: "objective".into(),
                    levels: objectives
                        .iter()
                        .map(|o| axis(o))
                        .collect::<Result<_, _>>()?,
                }],
                columns: objectives.len().min(3) as u32,
                scales: FacetScales::FreeY,
                empty: EmptyPanels::Show,
            });
            figure
        }
        DecisionView::Parallel => unreachable!("returned above"),
    };
    builder::stamp(&mut figure, "decision");
    let panels: Vec<String> = objectives
        .iter()
        .map(|o| axis(o))
        .collect::<Result<_, _>>()?;
    let mut push = |id: &str, label: &str, role: SeriesRole, marks: &[Mark]| {
        if marks.is_empty() {
            return;
        }
        let mut table = DataTable::new(id)
            .with(Column::number(
                "x",
                marks.iter().map(|m| Some(m.x)).collect(),
            ))
            .with(Column::number(
                "y",
                marks.iter().map(|m| Some(m.y)).collect(),
            ))
            .with(Column::text(
                "regimen",
                ColumnRole::Label,
                marks.iter().map(|m| Some(regimen(m.candidate))).collect(),
            ))
            .with(Column::number(
                "candidate",
                marks
                    .iter()
                    .map(|m| Some(m.candidate.index as f64))
                    .collect(),
            ));
        if matches!(view, DecisionView::Decisions { .. }) {
            table = table.with(Column::category(
                "objective",
                panels.clone(),
                marks.iter().map(|m| Some(m.panel as u32)).collect(),
            ));
        }
        figure.tables.push(table);
        let mut layer = Layer::new(id, label, role, Geom::Point);
        layer.table = Some(id.into());
        layer.mapping = Mapping {
            x: Some("x".into()),
            y: Some("y".into()),
            ..Mapping::default()
        };
        figure.layers.push(layer);
    };
    let mut notes = Vec::new();
    let mut counts = Vec::new();
    let mut drawn = 0;
    // The archive is drawn last, over what it dominates.
    for (k, status) in DecisionStatus::ALL.into_iter().enumerate().rev() {
        let mine: Vec<&CandidateResult> = report
            .candidates
            .iter()
            .filter(|c| status_of(report, c) == status)
            .collect();
        if mine.is_empty() {
            continue;
        }
        let placed: Vec<Mark> = mine.iter().flat_map(|c| marks(c)).collect();
        let without: Vec<&&CandidateResult> = mine.iter().filter(|c| marks(c).is_empty()).collect();
        drawn += placed.len();
        counts.push(format!("{} {}", mine.len(), status.name()));
        if let Some(first) = without.first() {
            notes.push(format!(
                "{} {} with no value to draw; the first, candidate {}: {}",
                without.len(),
                status.name(),
                first.index,
                first
                    .failure
                    .as_deref()
                    .unwrap_or("a criterion has no value")
            ));
        }
        push(
            &format!("status{k}"),
            status.name(),
            SeriesRole::Estimate,
            &placed,
        );
    }
    if drawn == 0 {
        return Err(format!(
            "insufficient inputs: none of the {} candidates has a value on these axes",
            report.candidates.len()
        ));
    }
    if let Some(r) = reference {
        push(
            "reference",
            "reference regimen",
            SeriesRole::Reference,
            &marks(r),
        );
    }
    if let Some(c) = chosen {
        push("chosen", "chosen", SeriesRole::Observed, &marks(c));
        notes.push(format!("chosen: {}", regimen(c)));
    }
    counts.reverse();
    figure.notes.push(format!(
        "{} candidates: {}",
        report.candidates.len(),
        counts.join(", ")
    ));
    figure.notes.append(&mut notes);
    figure
        .notes
        .push("nondominated among the candidates evaluated: an approximation of the front".into());
    Ok(figure)
}

fn parallel(
    title: &str,
    report: &DecisionReport,
    objectives: &[&str],
    chosen: Option<&CandidateResult>,
) -> Result<Figure, String> {
    let members: Vec<&CandidateResult> = report
        .selection
        .front
        .iter()
        .filter_map(|i| report.candidates.get(*i))
        .collect();
    if members.is_empty() {
        return Err("insufficient inputs: the archive has no member".into());
    }
    // A cost has the direction folded in: lower is better for every objective.
    let range = |k: usize| {
        let costs = members.iter().map(|m| m.cost_vector[k]);
        let low = costs.clone().fold(f64::INFINITY, f64::min);
        (low, costs.fold(f64::NEG_INFINITY, f64::max) - low)
    };
    let ranges: Vec<(f64, f64)> = (0..objectives.len()).map(range).collect();
    let mut figure = Figure::new(
        title,
        Scale::Discrete {
            label: "objective".into(),
            levels: objectives.iter().map(|o| (*o).to_string()).collect(),
        },
        Scale::continuous("share of the archive's range (0 best, 1 worst)"),
    );
    builder::stamp(&mut figure, "decision");
    let mut push = |id: &str, label: &str, role: SeriesRole, of: &[&CandidateResult]| {
        let rows: Vec<(usize, &CandidateResult)> = of
            .iter()
            .flat_map(|m| (0..objectives.len()).map(move |k| (k, *m)))
            .collect();
        figure.tables.push(
            DataTable::new(id)
                .with(Column::category(
                    "objective",
                    objectives.iter().map(|o| (*o).to_string()).collect(),
                    rows.iter().map(|(k, _)| Some(*k as u32)).collect(),
                ))
                .with(Column::number(
                    "share",
                    rows.iter()
                        .map(|(k, m)| {
                            let (low, width) = ranges[*k];
                            Some(if width > 0.0 {
                                (m.cost_vector[*k] - low) / width
                            } else {
                                0.0
                            })
                        })
                        .collect(),
                ))
                .with(Column::number(
                    "value",
                    rows.iter()
                        .map(|(k, m)| value_of(m, objectives[*k]))
                        .collect(),
                ))
                .with(Column::text(
                    "member",
                    ColumnRole::Label,
                    rows.iter()
                        .map(|(_, m)| Some(format!("candidate {}", m.index)))
                        .collect(),
                ))
                .with(Column::text(
                    "regimen",
                    ColumnRole::Label,
                    rows.iter().map(|(_, m)| Some(regimen(m))).collect(),
                )),
        );
        let mut layer = Layer::new(id, label, role, Geom::Line);
        layer.table = Some(id.into());
        layer.mapping = Mapping {
            x: Some("objective".into()),
            y: Some("share".into()),
            group: Some("member".into()),
            ..Mapping::default()
        };
        figure.layers.push(layer);
    };
    push(
        "archive",
        DecisionStatus::Archive.name(),
        SeriesRole::Estimate,
        &members,
    );
    if let Some(c) = chosen {
        push("chosen", "chosen", SeriesRole::Observed, &[c]);
        figure.notes.push(format!("chosen: {}", regimen(c)));
    }
    figure.notes.push(format!(
        "{} nondominated candidates of {}; the lines join one candidate's objectives, not values \
         between them",
        members.len(),
        report.candidates.len()
    ));
    Ok(figure)
}
