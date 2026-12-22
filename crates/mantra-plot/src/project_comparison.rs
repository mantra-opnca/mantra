//! A project comparison's figures (issues #290 and #87): the comparison record
//! (`mantra.comparison/v1alpha1`) resolved into the comparison builders' rows once, for the
//! workspace (`mantra ui`) and for `mantra plot comparison` alike. Every run is named by its
//! letter in the comparison (`A` the reference, then `B`, `C`, ... in the order the candidates
//! were named) and its attempt; an incompatible ranking or an uncommensurate uncertainty is said
//! on the figure, never drawn as a common contrast.

use crate::comparison::{
    estimate_differences, information_spectrum, subject_term_differences, EstimatePoint,
    EstimateRow, SpectrumRun, SubjectDifferenceRow,
};
use crate::Figure;
use mantra_project::comparison::{
    CandidateResult, Comparison, ParameterEstimate, RankingVerdict, SubjectCandidateTerm,
    SubjectStatus, UncertaintyVerdict, NULL_EIGENVALUE_RELATIVE_TOLERANCE,
};
use std::collections::{BTreeMap, BTreeSet};

/// Which figure of a comparison.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ComparisonView {
    /// Every candidate's estimates beside the reference's.
    Estimates,
    /// Every run's metric spectrum.
    Spectrum,
    /// One candidate's subject (or group) terms against the reference's.
    Subjects,
}

/// The mark of an attempt in `comparison`: `A` for the reference, then `B`, `C`, ... in the
/// order the candidates were named, every standing counted.
pub fn letter_of(comparison: &Comparison, attempt_id: &str) -> Option<char> {
    let position = comparison
        .candidates
        .iter()
        .position(|c| c.attempt_id == attempt_id)?;
    char::from_u32('A' as u32 + position as u32)
}

/// A run as the figures name it: its letter and its attempt.
pub fn named(comparison: &Comparison, result: &CandidateResult) -> String {
    match letter_of(comparison, &result.attempt_id) {
        Some(letter) => format!("{letter} {}", result.attempt_id),
        None => result.attempt_id.clone(),
    }
}

/// A subject's (or group unit's) row: its id, the reference's term, the candidate's term, the
/// difference and the row's standing in words.
pub type SubjectRow = (String, Option<f64>, Option<f64>, Option<f64>, String);

/// The subjects' rows in the plot's order: by the size of the difference, the compared
/// subjects first, then the failed and observation-less ones by name. A comparison's group
/// differences (issue #316) are its rows by unit.
pub fn subject_rows(comparison: &Comparison, candidate: &str, letter: char) -> Vec<SubjectRow> {
    type Unit<'a> = (
        &'a str,
        Option<f64>,
        &'a SubjectStatus,
        &'a BTreeMap<String, SubjectCandidateTerm>,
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

/// The figure of `view` for `comparison`; `candidate` is the index (in `results`, at least 1)
/// of the candidate the subjects view draws against the reference.
pub fn comparison_figure(
    comparison: &Comparison,
    view: ComparisonView,
    candidate: usize,
) -> Result<Figure, String> {
    let reference = comparison
        .results
        .first()
        .ok_or("the comparison holds no results")?;
    let candidate = comparison.results.get(candidate.max(1));
    let name = |r: &CandidateResult| named(comparison, r);
    let mut spec = match view {
        ComparisonView::Estimates => {
            let candidates = &comparison.results[1..];
            let point = |p: &ParameterEstimate| EstimatePoint {
                estimate: p.estimate,
                standard_deviation: p.standard_deviation,
                interval: p.interval.as_ref().map(|i| (i.lower, i.upper)),
            };
            let rows: Vec<EstimateRow> = reference
                .parameters
                .iter()
                .map(|p| EstimateRow {
                    parameter: p.id.clone(),
                    reference: point(p),
                    candidates: candidates
                        .iter()
                        .map(|c| c.parameters.iter().find(|q| q.id == p.id).map(point))
                        .collect(),
                })
                .collect();
            let interval_definition = comparison
                .results
                .iter()
                .flat_map(|r| r.parameters.iter())
                .find_map(|p| p.interval.as_ref().map(|i| i.definition.clone()));
            // The metric the standard deviations come from: its operator where every report
            // states the same one, else each report's own.
            let metrics: BTreeSet<String> = comparison
                .results
                .iter()
                .filter_map(|r| r.spectrum.as_ref())
                .map(|s| s.operator.clone())
                .collect();
            let standard_deviation_definition = match metrics.len() {
                0 => None,
                1 => metrics.iter().next().cloned(),
                _ => Some("each report's own metric".to_string()),
            };
            let names: Vec<String> = candidates.iter().map(name).collect();
            let mut spec = estimate_differences(
                &name(reference),
                &names.iter().map(String::as_str).collect::<Vec<_>>(),
                &rows,
                interval_definition.as_deref(),
                standard_deviation_definition.as_deref(),
            );
            if let UncertaintyVerdict::Incompatible { .. }
            | UncertaintyVerdict::Unavailable { .. } = &comparison.uncertainty
            {
                spec.notes.insert(
                    0,
                    format!(
                        "uncertainty {}",
                        match &comparison.uncertainty {
                            UncertaintyVerdict::Incompatible { .. } => "not commensurate",
                            _ => "unavailable",
                        }
                    ),
                );
            }
            spec
        }
        ComparisonView::Spectrum => {
            let runs: Vec<SpectrumRun> = comparison
                .results
                .iter()
                .filter_map(|r| {
                    let s = r.spectrum.as_ref()?;
                    Some(SpectrumRun {
                        name: name(r),
                        operator: s.operator.clone(),
                        chart: s.chart.clone(),
                        eigenvalues: s.eigenvalues.clone(),
                        // A comparison records the rank, not each direction's class.
                        signs: Vec::new(),
                        numerical_rank: s.numerical_rank as usize,
                        rank_tolerance: s.rank_tolerance,
                        outcome: s.outcome.clone(),
                    })
                })
                .collect();
            let mut spec = information_spectrum(&runs, NULL_EIGENVALUE_RELATIVE_TOLERANCE);
            if runs.is_empty() {
                spec.notes
                    .push("no uncertainty report with a metric spectrum".into());
            }
            spec
        }
        ComparisonView::Subjects => {
            let candidate_id = candidate.map(|c| c.attempt_id.as_str()).unwrap_or("none");
            let letter = candidate
                .and_then(|c| letter_of(comparison, &c.attempt_id))
                .unwrap_or('B');
            let rows: Vec<SubjectDifferenceRow> = subject_rows(comparison, candidate_id, letter)
                .into_iter()
                .map(|(subject, _, _, difference, status)| SubjectDifferenceRow {
                    subject,
                    difference,
                    status: if status.contains("failed") {
                        "failed".into()
                    } else if status == "compared" {
                        "evaluated".into()
                    } else {
                        status
                    },
                })
                .collect();
            let objective = comparison
                .subject_differences
                .as_ref()
                .map(|d| d.objective_name.as_str())
                .unwrap_or(reference.objective_name.as_str());
            let mut spec = subject_term_differences(
                objective,
                &name(reference),
                &candidate.map(name).unwrap_or_else(|| "none".into()),
                &rows,
            );
            if let RankingVerdict::Incompatible { reasons } = &comparison.ranking {
                spec.notes.clear();
                spec.notes.push("incompatible for direct comparison".into());
                spec.notes.extend(reasons.iter().cloned());
            }
            spec
        }
    };
    spec.provenance.attempt_id = Some(reference.attempt_id.clone());
    Ok(spec)
}
