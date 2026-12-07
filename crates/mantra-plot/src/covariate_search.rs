//! Covariate search paths and candidate evidence (issue #380): what a search or a screen tried,
//! in the order it tried it, each candidate's statistic against the threshold it was read
//! against and what became of it.
//!
//! Every source lowers to one [`SearchEvidence`]: steps in order, each with its candidates. A
//! candidate has a status of a fixed list ([`CandidateStatus`], drawn in that order so a status
//! keeps its place in the legend); one with no statistic (a failed fit, a refused or unevaluated
//! candidate) is counted and named in the notes, never drawn at a made-up value. A penalty path
//! (LASSO) and a projection path (projpred) are paths over a penalty or a size, not candidate
//! tests, and have figures of their own.

use crate::{
    builder, Column, ColumnRole, DataTable, EmptyPanels, Facet, FacetScales, FacetVariable, Figure,
    Geom, IntervalDefinition, Layer, Mapping, Qualification, ReferenceLine, Scale, SeriesRole,
    Transform,
};
use mantra_postre::methods::{LassoReport, StepwiseReport};
use mantra_postre::projpred::ProjpredReport;
use mantra_screening::covariate_score::report::{
    CandidateOutcome, CovariateScreeningReport, GateDecision,
};
use mantra_screening::covariate_search::search::CovariateSearchReport;
use mantra_screening::covariate_search::stepwise::StepwiseCandidate;

/// What became of a candidate, in the order the legend lists them.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum CandidateStatus {
    /// The change its step took (added going forward, removed going backward), or a screened
    /// candidate its gate passed.
    Chosen,
    /// Met its threshold and was not the step's choice: still a candidate of the next step.
    Eligible,
    /// Did not meet its threshold.
    NotPassed,
    /// Evaluated, and not qualified: its gate read nothing.
    Unqualified,
    /// Its fit or evaluation failed.
    Failed,
    /// Refused before evaluation.
    Refused,
}

impl CandidateStatus {
    pub const ALL: [Self; 6] = [
        Self::Chosen,
        Self::Eligible,
        Self::NotPassed,
        Self::Unqualified,
        Self::Failed,
        Self::Refused,
    ];

    pub fn name(self) -> &'static str {
        match self {
            Self::Chosen => "chosen",
            Self::Eligible => "met its threshold, not chosen",
            Self::NotPassed => "did not meet its threshold",
            Self::Unqualified => "unqualified",
            Self::Failed => "failed",
            Self::Refused => "refused",
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct Candidate {
    pub label: String,
    pub statistic: Option<f64>,
    pub threshold: Option<f64>,
    /// The Monte Carlo standard error of the statistic, where its backend reports one.
    pub standard_error: Option<f64>,
    pub status: CandidateStatus,
    /// Why it has no statistic or no decision.
    pub reason: Option<String>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Step {
    /// `1 forward`, `2 backward`, ...: unique, in order.
    pub label: String,
    pub candidates: Vec<Candidate>,
    /// Groups the step set aside without fitting them (not queued by a sample test, stashed).
    pub deferred: Vec<String>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct SearchEvidence {
    pub method: String,
    pub objective: String,
    /// The axis label of the statistic.
    pub statistic: String,
    /// What a step's `deferred` groups are (`not queued by the sample test`, `stashed`).
    pub deferred: String,
    pub steps: Vec<Step>,
    pub notes: Vec<String>,
}

fn stepwise_candidate(c: &StepwiseCandidate, chosen: Option<&str>, backward: bool) -> Candidate {
    let status = match (&c.failure, c.delta_ofv) {
        (Some(_), _) | (None, None) => CandidateStatus::Failed,
        (None, Some(delta)) => {
            if chosen == Some(c.change.as_str()) {
                CandidateStatus::Chosen
            } else if (delta >= c.threshold) != backward {
                CandidateStatus::Eligible
            } else {
                CandidateStatus::NotPassed
            }
        }
    };
    Candidate {
        label: c.change.clone(),
        statistic: c.failure.is_none().then_some(c.delta_ofv).flatten(),
        threshold: Some(c.threshold),
        standard_error: c.delta_standard_error,
        status,
        reason: c.failure.clone(),
    }
}

const STEPWISE_STATISTIC: &str = "change in 2 x the objective";

fn stepwise_notes(fits: usize, failed_fits: usize) -> Vec<String> {
    vec![
        format!("{fits} distinct structures fitted, {failed_fits} with no fit"),
        "forward: a candidate meets its threshold where adding it lowers 2 x the objective by at \
         least that much; backward: where removing it raises it by less"
            .into(),
    ]
}

/// A structure search (`mantra search-covariates`, `mantra postre search`).
pub fn search_evidence(report: &CovariateSearchReport) -> SearchEvidence {
    let steps = report
        .steps
        .iter()
        .map(|step| Step {
            label: format!("{} {}", step.iteration, step.phase.replace('_', " ")),
            candidates: step
                .candidates
                .iter()
                .map(|c| {
                    stepwise_candidate(
                        c,
                        step.chosen.as_deref(),
                        step.phase.starts_with("backward"),
                    )
                })
                .collect(),
            deferred: step
                .tests
                .iter()
                .filter(|t| !t.queued)
                .map(|t| t.group.clone())
                .collect(),
        })
        .collect();
    let mut notes = stepwise_notes(report.fits, report.failed_fits);
    notes.push(format!("stop: {}", report.stop));
    notes.push(match &report.selected {
        Some(selected) => format!("selected: {selected}"),
        None => format!(
            "no structure selected{}",
            report
                .failure
                .as_ref()
                .map(|f| format!(": {f}"))
                .unwrap_or_default()
        ),
    });
    SearchEvidence {
        method: report.method.clone(),
        objective: report.objective.clone(),
        statistic: STEPWISE_STATISTIC.into(),
        deferred: "not queued by the test on the conditional samples".into(),
        steps,
        notes,
    }
}

/// A stepwise or SCM+ search on a bank (`mantra postre stepwise`).
pub fn stepwise_evidence(report: &StepwiseReport) -> SearchEvidence {
    let steps = report
        .steps
        .iter()
        .enumerate()
        .map(|(k, step)| Step {
            label: format!("{} {}", k + 1, step.phase.replace('_', " ")),
            candidates: step
                .candidates
                .iter()
                .map(|c| {
                    stepwise_candidate(
                        c,
                        step.chosen.as_deref(),
                        step.phase.starts_with("backward"),
                    )
                })
                .collect(),
            deferred: step.stashed.clone(),
        })
        .collect();
    let mut notes = stepwise_notes(report.fits, report.failed_fits);
    notes.push(match &report.selected {
        Some(selected) => format!("selected: {selected}"),
        None => format!(
            "no structure selected{}",
            report
                .failure
                .as_ref()
                .map(|f| format!(": {f}"))
                .unwrap_or_default()
        ),
    });
    SearchEvidence {
        method: "stepwise".into(),
        objective: report.objective.clone(),
        statistic: STEPWISE_STATISTIC.into(),
        deferred: "stashed by the scope reduction".into(),
        steps,
        notes,
    }
}

/// A score screen (`mantra screen-covariates`): one step, each candidate's gate p-value as
/// `-log10 p` against the gate's `-log10 alpha`.
pub fn screening_evidence(report: &CovariateScreeningReport) -> SearchEvidence {
    let alpha = report.request.gate.alpha;
    let candidates = report
        .candidates
        .iter()
        .map(|c| {
            let p = c.gate.adjusted_p_value.or(c.gate.p_value);
            let (status, reason) = match (c.outcome, c.gate.decision) {
                (CandidateOutcome::Refused, _) => (
                    CandidateStatus::Refused,
                    c.refusal.as_ref().map(|r| format!("{r:?}")),
                ),
                (CandidateOutcome::EvaluationFailed, _) => {
                    (CandidateStatus::Failed, c.error.clone())
                }
                (_, GateDecision::Passed) => (CandidateStatus::Chosen, None),
                (_, GateDecision::NotPassed) => (CandidateStatus::NotPassed, None),
                (_, GateDecision::NotDecided) => (
                    CandidateStatus::Unqualified,
                    Some(c.unqualified_because.join("; ")),
                ),
            };
            Candidate {
                label: c.id.clone(),
                statistic: p
                    .filter(|p| *p > 0.0)
                    .map(|p| -mantra_types::math::log10(p)),
                threshold: Some(-mantra_types::math::log10(alpha)),
                standard_error: None,
                status,
                reason,
            }
        })
        .collect();
    let counts = &report.counts;
    SearchEvidence {
        method: "score screen".into(),
        objective: report.objective.clone(),
        statistic: "-log10 of the gate's p-value".into(),
        deferred: String::new(),
        steps: vec![Step {
            label: "score test at the fitted null".into(),
            candidates,
            deferred: Vec::new(),
        }],
        notes: vec![
            format!(
                "gate: {:?} statistic, alpha {alpha}, multiplicity {:?} over {} declared candidates; reference {}",
                report.request.gate.statistic,
                report.request.gate.multiplicity,
                report.family_size,
                report.reference_distribution
            ),
            format!(
                "{} declared: {} refused, {} failed, {} evaluated ({} qualified, {} unqualified); {} passed, {} not passed, {} not decided",
                counts.declared,
                counts.refused,
                counts.evaluation_failed,
                counts.evaluated,
                counts.qualified,
                counts.unqualified,
                counts.passed,
                counts.not_passed,
                counts.not_decided
            ),
            "chosen: passed the gate; a passed candidate is a screening result, not a selected model".into(),
        ],
    }
}

/// How a search's evidence is laid out.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SearchView {
    /// The steps along x in order, every candidate's statistic above its step.
    Path,
    /// A row per candidate, a panel per step, each row's threshold marked on it.
    Candidates,
}

fn number(value: f64) -> String {
    let text = format!("{value:.4}");
    let text = text.trim_end_matches('0').trim_end_matches('.');
    if text.is_empty() || text == "-" {
        "0".into()
    } else {
        text.to_string()
    }
}

/// The search's figure. A candidate with no statistic is named in the notes; a search that
/// tried no candidate with a statistic has nothing to draw and is refused by name.
pub fn search_figure(
    title: &str,
    evidence: &SearchEvidence,
    view: SearchView,
) -> Result<Figure, String> {
    struct Row<'a> {
        step: usize,
        candidate: &'a Candidate,
    }
    let rows: Vec<Row> = evidence
        .steps
        .iter()
        .enumerate()
        .flat_map(|(step, s)| {
            s.candidates
                .iter()
                .map(move |candidate| Row { step, candidate })
        })
        .collect();
    let drawn: Vec<&Row> = rows
        .iter()
        .filter(|r| r.candidate.statistic.is_some())
        .collect();
    if drawn.is_empty() {
        return Err(format!(
            "insufficient inputs: the {} report has no candidate with a statistic ({} steps, {} candidates)",
            evidence.method,
            evidence.steps.len(),
            rows.len()
        ));
    }
    // Steps that tried something: the others are named, not given an empty column or panel.
    let step_levels: Vec<String> = evidence
        .steps
        .iter()
        .enumerate()
        .filter(|(k, _)| drawn.iter().any(|r| r.step == *k))
        .map(|(_, s)| s.label.clone())
        .collect();
    let step_code = |step: usize| {
        step_levels
            .iter()
            .position(|l| *l == evidence.steps[step].label)
            .map(|i| i as u32)
    };
    let mut candidate_levels: Vec<String> = Vec::new();
    for row in &drawn {
        if !candidate_levels.contains(&row.candidate.label) {
            candidate_levels.push(row.candidate.label.clone());
        }
    }
    let candidate_code = |label: &str| {
        candidate_levels
            .iter()
            .position(|l| l == label)
            .map(|i| i as u32)
    };
    let statistic = Scale::continuous(evidence.statistic.clone());
    let steps_scale = Scale::Discrete {
        label: "step".into(),
        levels: step_levels.clone(),
    };
    let candidates_scale = Scale::Discrete {
        label: "candidate".into(),
        levels: candidate_levels.clone(),
    };
    let by_candidate = view == SearchView::Candidates;
    let mut figure = if by_candidate {
        Figure::new(title, statistic, candidates_scale)
    } else {
        Figure::new(title, steps_scale, statistic)
    };
    builder::stamp(&mut figure, "covariate-search");
    let (value_axis, level_axis) = if by_candidate { ("x", "y") } else { ("y", "x") };
    let level_column = if by_candidate { "candidate" } else { "step" };
    let table_of = |id: &str, mine: &[&&Row], values: Vec<Option<f64>>| {
        let mut table = DataTable::new(id)
            .with(Column::category(
                "step",
                step_levels.clone(),
                mine.iter().map(|r| step_code(r.step)).collect(),
            ))
            .with(Column::category(
                "candidate",
                candidate_levels.clone(),
                mine.iter()
                    .map(|r| candidate_code(&r.candidate.label))
                    .collect(),
            ))
            .with(Column::text(
                "change",
                ColumnRole::Label,
                mine.iter()
                    .map(|r| Some(r.candidate.label.clone()))
                    .collect(),
            ))
            .with(Column::number("value", values));
        let errors: Vec<Option<f64>> = mine.iter().map(|r| r.candidate.standard_error).collect();
        if errors.iter().any(Option::is_some) {
            let bound = |sign: f64| {
                mine.iter()
                    .map(|r| {
                        r.candidate
                            .standard_error
                            .zip(r.candidate.statistic)
                            .map(|(se, v)| v + sign * se)
                    })
                    .collect::<Vec<_>>()
            };
            table = table
                .with(Column::number("lower", bound(-1.0)))
                .with(Column::number("upper", bound(1.0)));
        }
        table
    };
    let mapping = |with_error: bool| {
        let mut m = Mapping::default();
        let (value, level) = (Some("value".to_string()), Some(level_column.to_string()));
        if by_candidate {
            m.x = value;
            m.y = level;
            if with_error {
                m.xmin = Some("lower".into());
                m.xmax = Some("upper".into());
            }
        } else {
            m.y = value;
            m.x = level;
            if with_error {
                m.ymin = Some("lower".into());
                m.ymax = Some("upper".into());
            }
        }
        m
    };
    let _ = (value_axis, level_axis);
    for (k, status) in CandidateStatus::ALL.into_iter().enumerate() {
        let mine: Vec<&&Row> = drawn
            .iter()
            .filter(|r| r.candidate.status == status)
            .collect();
        if mine.is_empty() {
            continue;
        }
        let id = format!("status{k}");
        let with_error = mine.iter().any(|r| r.candidate.standard_error.is_some());
        figure.tables.push(table_of(
            &id,
            &mine,
            mine.iter().map(|r| r.candidate.statistic).collect(),
        ));
        let mut layer = Layer::new(&id, status.name(), SeriesRole::Estimate, Geom::Point);
        layer.table = Some(id.clone());
        layer.mapping = mapping(with_error);
        if with_error {
            layer.interval = Some(IntervalDefinition {
                description: "the statistic plus and minus its Monte Carlo standard error".into(),
                source: Some(format!("{} backend", evidence.objective)),
                level: None,
                scale: None,
                qualification: Qualification::NotStated,
            });
        }
        figure.layers.push(layer);
    }
    if !by_candidate {
        // The path names what each step chose; every candidate is named by `candidates`.
        for step in &evidence.steps {
            for c in step
                .candidates
                .iter()
                .filter(|c| c.status == CandidateStatus::Chosen)
            {
                figure
                    .notes
                    .push(format!("{}: chose {}", step.label, c.label));
            }
        }
        figure
            .notes
            .push("each mark is one candidate; `--view candidates` names them".into());
    }
    // Thresholds: one line where every candidate was read against the same number (and the view
    // has one value axis position for it), a mark per candidate otherwise.
    let thresholds: Vec<f64> = drawn.iter().filter_map(|r| r.candidate.threshold).collect();
    let common = thresholds
        .first()
        .filter(|first| {
            thresholds
                .iter()
                .all(|t| (t - **first).abs() <= 1e-12 * first.abs())
        })
        .copied();
    match common {
        Some(threshold) => {
            // The line is on the axis: the value scale spans the statistics and the threshold.
            let mut low = threshold;
            let mut high = threshold;
            for r in &drawn {
                if let Some(value) = r.candidate.statistic {
                    let error = r.candidate.standard_error.unwrap_or(0.0);
                    low = low.min(value - error);
                    high = high.max(value + error);
                }
            }
            let margin = 0.05 * (high - low).max(f64::MIN_POSITIVE);
            let value_scale = if by_candidate {
                &mut figure.x
            } else {
                &mut figure.y
            };
            if let Scale::Continuous { limits, .. } = value_scale {
                *limits = Some([low - margin, high + margin]);
            }
            figure.push_reference(
                "threshold",
                if by_candidate {
                    ReferenceLine::Vertical { x: threshold }
                } else {
                    ReferenceLine::Horizontal { y: threshold }
                },
            );
            figure.notes.push(format!(
                "line: the threshold every candidate was read against, {}",
                number(threshold)
            ));
        }
        None if by_candidate && !thresholds.is_empty() => {
            let mine: Vec<&&Row> = drawn
                .iter()
                .filter(|r| r.candidate.threshold.is_some())
                .collect();
            figure.tables.push(table_of(
                "thresholds",
                &mine,
                mine.iter().map(|r| r.candidate.threshold).collect(),
            ));
            let mut layer =
                Layer::new("thresholds", "threshold", SeriesRole::Reference, Geom::Tick);
            layer.table = Some("thresholds".into());
            layer.mapping = mapping(false);
            figure.layers.push(layer);
        }
        None => {
            let mut distinct: Vec<f64> = Vec::new();
            for t in &thresholds {
                if !distinct.iter().any(|d| (d - t).abs() <= 1e-12 * t.abs()) {
                    distinct.push(*t);
                }
            }
            figure.notes.push(format!(
                "thresholds differ by candidate ({}): `--view candidates` marks each on its row",
                distinct
                    .iter()
                    .map(|t| number(*t))
                    .collect::<Vec<_>>()
                    .join(", ")
            ));
        }
    }
    if by_candidate && step_levels.len() > 1 {
        figure.facet = Some(Facet::Wrap {
            variables: vec![FacetVariable {
                column: "step".into(),
                label: "step".into(),
                levels: step_levels.clone(),
            }],
            columns: step_levels.len().min(3) as u32,
            scales: FacetScales::Fixed,
            empty: EmptyPanels::Show,
        });
    } else if by_candidate {
        figure.notes.push(format!("step: {}", step_levels[0]));
    }
    figure
        .notes
        .push(format!("{} on {}", evidence.method, evidence.objective));
    for (k, step) in evidence.steps.iter().enumerate() {
        let none: Vec<String> = step
            .candidates
            .iter()
            .filter(|c| c.statistic.is_none())
            .map(|c| {
                format!(
                    "{} ({}{})",
                    c.label,
                    c.status.name(),
                    c.reason
                        .as_ref()
                        .map(|r| format!(": {r}"))
                        .unwrap_or_default()
                )
            })
            .collect();
        if !none.is_empty() {
            figure.notes.push(format!(
                "{}: no statistic for {}",
                step.label,
                none.join("; ")
            ));
        }
        if !step.deferred.is_empty() {
            figure.notes.push(format!(
                "{}: {}: {}",
                step.label,
                evidence.deferred,
                step.deferred.join(", ")
            ));
        }
        let _ = k;
    }
    let idle: Vec<&str> = evidence
        .steps
        .iter()
        .filter(|s| s.candidates.is_empty())
        .map(|s| s.label.as_str())
        .collect();
    if !idle.is_empty() {
        figure.notes.push(format!(
            "steps that fitted no candidate: {}",
            idle.join(", ")
        ));
    }
    figure.notes.extend(evidence.notes.iter().cloned());
    Ok(figure)
}

/// A LASSO penalty path (`mantra postre lasso`): each coefficient in the penalty's own units
/// (`u_k beta_k`) against the penalty, the chosen penalty marked. A penalty with no solution is
/// named; the path has no candidate tests.
pub fn lasso_figure(title: &str, report: &LassoReport) -> Result<Figure, String> {
    let solved: Vec<(f64, &[f64])> = report
        .path
        .iter()
        .filter_map(|e| {
            e.point
                .as_ref()
                .map(|p| (e.lambda, p.coefficients.as_slice()))
        })
        .filter(|(lambda, _)| *lambda > 0.0)
        .collect();
    if solved.len() < 2 {
        return Err(format!(
            "insufficient inputs: a penalty path needs two solved penalties, and this report has {}{}",
            solved.len(),
            report.failure.as_ref().map(|f| format!(" ({f})")).unwrap_or_default()
        ));
    }
    let mut figure = Figure::new(
        title,
        Scale::continuous("penalty (lambda)").with_transform(Transform::Log10),
        Scale::continuous("standardized coefficient (u x beta)"),
    );
    builder::stamp(&mut figure, "covariate-search");
    for (k, label) in report.coefficient_labels.iter().enumerate() {
        let unit = report.units.get(k).copied().unwrap_or(1.0);
        let id = format!("coefficient{k}");
        figure.tables.push(
            DataTable::new(&id)
                .with(Column::finite("lambda", solved.iter().map(|(l, _)| *l)))
                .with(Column::number(
                    "coefficient",
                    solved
                        .iter()
                        .map(|(_, c)| c.get(k).map(|b| unit * b))
                        .collect(),
                )),
        );
        let mut layer = Layer::new(&id, label, SeriesRole::Estimate, Geom::Line);
        layer.table = Some(id.clone());
        layer.mapping = Mapping::xy("lambda", "coefficient");
        figure.layers.push(layer);
    }
    figure.push_reference("zero", ReferenceLine::Horizontal { y: 0.0 });
    match report.lambda_chosen {
        Some(lambda) => {
            figure.push_reference("chosen penalty", ReferenceLine::Vertical { x: lambda });
            figure.notes.push(format!(
                "vertical line: the chosen penalty, {} (rule {:?}); selected: {}",
                number(lambda),
                report.rule,
                if report.selected_groups.is_empty() {
                    "no group".to_string()
                } else {
                    report.selected_groups.join(", ")
                }
            ));
        }
        None => figure.notes.push(format!(
            "no penalty was chosen{}",
            report
                .failure
                .as_ref()
                .map(|f| format!(": {f}"))
                .unwrap_or_default()
        )),
    }
    let failed: Vec<String> = report
        .path
        .iter()
        .filter_map(|e| {
            e.failure
                .as_ref()
                .map(|f| format!("{} ({f})", number(e.lambda)))
        })
        .collect();
    figure.notes.push(format!(
        "{} penalties, {} solved{}",
        report.path.len(),
        solved.len(),
        if failed.is_empty() {
            String::new()
        } else {
            format!("; no solution at {}", failed.join("; "))
        }
    ));
    if !report.unpenalized.is_empty() {
        figure.notes.push(format!(
            "unpenalized (forced): {}",
            report.unpenalized.join(", ")
        ));
    }
    if !report.below_cutoff.is_empty() {
        figure.notes.push(format!(
            "active at the chosen penalty and below the coefficient cutoff, not selected: {}",
            report.below_cutoff.join(", ")
        ));
    }
    figure
        .notes
        .push(format!("group LASSO on {}", report.objective));
    Ok(figure)
}

/// A projection path (`mantra postre projpred`): each size's held-out score minus the best
/// size's, with the paired difference's standard error, the selected size marked.
pub fn projpred_figure(title: &str, report: &ProjpredReport) -> Result<Figure, String> {
    let scored: Vec<_> = report
        .path
        .iter()
        .filter(|s| s.difference_from_best.is_some())
        .collect();
    if scored.is_empty() {
        return Err(format!(
            "insufficient inputs: no size of the projection path has a held-out score{}",
            if report.failures.is_empty() {
                String::new()
            } else {
                format!(" ({})", report.failures.join("; "))
            }
        ));
    }
    let mut figure = Figure::new(
        title,
        Scale::continuous("groups in the projected structure"),
        Scale::continuous("held-out score minus the best size's"),
    );
    builder::stamp(&mut figure, "covariate-search");
    let bound = |sign: f64| {
        scored
            .iter()
            .map(|s| {
                s.difference_from_best
                    .zip(s.difference_from_best_se)
                    .map(|(d, se)| d + sign * se)
            })
            .collect::<Vec<_>>()
    };
    figure.tables.push(
        DataTable::new("path")
            .with(Column::finite("size", scored.iter().map(|s| s.size as f64)))
            .with(Column::number(
                "difference",
                scored.iter().map(|s| s.difference_from_best).collect(),
            ))
            .with(Column::number("lower", bound(-1.0)))
            .with(Column::number("upper", bound(1.0)))
            .with(Column::text(
                "added",
                ColumnRole::Label,
                scored.iter().map(|s| s.added.clone()).collect(),
            )),
    );
    let mut line = Layer::new("line", "projection path", SeriesRole::Estimate, Geom::Line);
    line.table = Some("path".into());
    line.mapping = Mapping::xy("size", "difference");
    line.in_legend = false;
    figure.layers.push(line);
    let mut points = Layer::new(
        "sizes",
        "projection path",
        SeriesRole::Estimate,
        Geom::Point,
    );
    points.table = Some("path".into());
    points.mapping = Mapping {
        ymin: Some("lower".into()),
        ymax: Some("upper".into()),
        ..Mapping::xy("size", "difference")
    };
    points.interval = Some(IntervalDefinition {
        description: "the difference plus and minus the paired difference's standard error over subject folds".into(),
        source: Some(report.objective.clone()),
        level: None,
        scale: None,
        qualification: Qualification::NotStated,
    });
    points.in_legend = false;
    figure.layers.push(points);
    figure.push_reference("best", ReferenceLine::Horizontal { y: 0.0 });
    if let Some(size) = report.selected_size {
        figure.push_reference("selected size", ReferenceLine::Vertical { x: size as f64 });
        figure.notes.push(format!(
            "vertical line: the selected size, {size} (baseline {:?}): {}",
            report.baseline,
            if report.selected_groups.is_empty() {
                "no group".to_string()
            } else {
                report.selected_groups.join(", ")
            }
        ));
    } else {
        figure.notes.push("no size was selected".into());
    }
    figure.notes.push(format!(
        "order raised: {}",
        report
            .path
            .iter()
            .filter_map(|s| s.added.as_ref().map(|a| format!("{} {a}", s.size)))
            .collect::<Vec<_>>()
            .join(", ")
    ));
    let unscored = report.path.len() - scored.len();
    let failed_draws: usize = report.path.iter().map(|s| s.failed_draws).sum();
    figure.notes.push(format!(
        "{} sizes, {unscored} with no held-out score; {failed_draws} search draws with no projection over the path",
        report.path.len()
    ));
    figure.notes.extend(report.failures.iter().cloned());
    figure
        .notes
        .push(format!("{} on {}", report.method, report.objective));
    Ok(figure)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn candidate(
        label: &str,
        statistic: Option<f64>,
        threshold: f64,
        status: CandidateStatus,
    ) -> Candidate {
        Candidate {
            label: label.into(),
            statistic,
            threshold: Some(threshold),
            standard_error: None,
            status,
            reason: statistic.is_none().then(|| "no fit".to_string()),
        }
    }

    fn evidence() -> SearchEvidence {
        SearchEvidence {
            method: "stepwise".into(),
            objective: "LaplaceContinuous".into(),
            statistic: STEPWISE_STATISTIC.into(),
            deferred: "stashed".into(),
            steps: vec![
                Step {
                    label: "1 forward".into(),
                    candidates: vec![
                        candidate("CL~WT", Some(13.8), 3.84, CandidateStatus::Chosen),
                        candidate("V~WT", Some(5.0), 3.84, CandidateStatus::Eligible),
                        candidate("CL~AGE", Some(0.2), 3.84, CandidateStatus::NotPassed),
                        candidate("V~SEX", None, 5.99, CandidateStatus::Failed),
                    ],
                    deferred: vec!["KA~WT".into()],
                },
                Step {
                    label: "2 backward".into(),
                    candidates: Vec::new(),
                    deferred: Vec::new(),
                },
            ],
            notes: vec!["4 distinct structures fitted, 1 with no fit".into()],
        }
    }

    #[test]
    fn statuses_keep_their_order_and_a_candidate_with_no_statistic_is_named_not_drawn() {
        let figure = search_figure("s", &evidence(), SearchView::Path).unwrap();
        let names: Vec<&str> = figure
            .layers
            .iter()
            .filter(|l| l.geom == Geom::Point)
            .map(|l| l.name.as_str())
            .collect();
        assert_eq!(
            names,
            [
                "chosen",
                "met its threshold, not chosen",
                "did not meet its threshold"
            ]
        );
        let chosen = figure.table("status0").unwrap();
        assert_eq!(
            chosen.column("value").unwrap().values.number_at(0),
            Some(13.8)
        );
        assert_eq!(
            chosen.column("change").unwrap().values.text_at(0),
            Some("CL~WT")
        );
        let drawn: usize = figure
            .tables
            .iter()
            .filter(|t| t.id.starts_with("status"))
            .map(DataTable::rows)
            .sum();
        assert_eq!(drawn, 3);
        assert!(figure.notes.iter().any(|n| n == "1 forward: chose CL~WT"));
        let notes = figure.notes.join("\n");
        assert!(
            notes.contains("1 forward: no statistic for V~SEX (failed: no fit)"),
            "{notes}"
        );
        assert!(notes.contains("1 forward: stashed: KA~WT"), "{notes}");
        assert!(
            notes.contains("steps that fitted no candidate: 2 backward"),
            "{notes}"
        );
        // One threshold among the drawn candidates: a line, named.
        assert!(notes.contains("3.84"), "{notes}");
        assert!(
            figure.problems(&[]).is_empty(),
            "{:?}",
            figure.problems(&[])
        );
    }

    #[test]
    fn differing_thresholds_are_marked_per_row_and_nothing_to_draw_is_refused() {
        let mut e = evidence();
        e.steps[0].candidates[1].threshold = Some(5.99);
        let by_row = search_figure("s", &e, SearchView::Candidates).unwrap();
        let ticks = by_row.table("thresholds").unwrap();
        assert_eq!(ticks.rows(), 3);
        assert_eq!(
            ticks.column("value").unwrap().values.number_at(1),
            Some(5.99)
        );
        let along = search_figure("s", &e, SearchView::Path).unwrap();
        assert!(along.table("thresholds").is_none());
        assert!(along
            .notes
            .iter()
            .any(|n| n.contains("thresholds differ by candidate (3.84, 5.99)")));
        for c in &mut e.steps[0].candidates {
            c.statistic = None;
        }
        let refused = search_figure("s", &e, SearchView::Path).unwrap_err();
        assert!(refused.starts_with("insufficient inputs"), "{refused}");
    }
}
