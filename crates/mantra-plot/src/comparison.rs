//! Plots of a comparison over attempts (issue #290, Stage 3 of `mantra ui`): parameter
//! estimates side by side as relative differences with the intervals their reports declare,
//! the metric spectra under their operator and chart with the null cutoff, and every subject's
//! objective-term difference with failed and observation-less subjects kept as their own
//! series. The inputs are the few values the plots read, filled by whoever holds the
//! comparison record; a comparison's names (attempt ids) are the series names.

use crate::{Axis, AxisScale, Band, Marker, PlotKind, PlotSpec, Point, Series, SeriesRole};

/// One parameter of one run, as the comparison reports it.
#[derive(Debug, Clone, PartialEq)]
pub struct EstimateRow {
    pub parameter: String,
    pub reference_estimate: f64,
    pub reference_interval: Option<(f64, f64)>,
    pub candidate_estimate: Option<f64>,
    pub candidate_interval: Option<(f64, f64)>,
}

/// Relative differences of a candidate's estimates from the reference's, one row per
/// parameter (y is the row index, labelled with the parameter), each side a point with the
/// interval its report declares as a band; `interval_definition` names that interval. A
/// parameter the candidate does not estimate is a note, not a point.
pub fn estimate_differences(
    reference: &str,
    candidate: &str,
    rows: &[EstimateRow],
    interval_definition: Option<&str>,
) -> PlotSpec {
    let mut spec = PlotSpec::new(
        format!("estimates: {candidate} relative to {reference}"),
        PlotKind::Scatter,
        Axis {
            label: "relative difference".into(),
            unit: Some("%".into()),
            scale: AxisScale::Linear,
        },
        Axis::new("parameter"),
    );
    let percent = |value: f64, base: f64| -> Option<f64> {
        if base == 0.0 || !base.is_finite() || !value.is_finite() {
            None
        } else {
            Some(100.0 * (value - base) / base.abs())
        }
    };
    let mut reference_series = Series {
        name: reference.to_string(),
        role: SeriesRole::Observed,
        marker: Marker::Point,
        points: Vec::new(),
        labels: Vec::new(),
        uncertainty: None,
    };
    let mut candidate_series = Series {
        name: candidate.to_string(),
        role: SeriesRole::Estimate,
        marker: Marker::Point,
        points: Vec::new(),
        labels: Vec::new(),
        uncertainty: None,
    };
    let mut reference_band = (Vec::new(), Vec::new());
    let mut candidate_band = (Vec::new(), Vec::new());
    let mut not_shared = Vec::new();
    for (index, row) in rows.iter().enumerate() {
        let y = index as f64;
        reference_series.points.push(Point { x: 0.0, y });
        reference_series.labels.push(row.parameter.clone());
        if let Some((lower, upper)) = row.reference_interval {
            if let (Some(lower), Some(upper)) = (
                percent(lower, row.reference_estimate),
                percent(upper, row.reference_estimate),
            ) {
                reference_band.0.push(Point { x: lower, y });
                reference_band.1.push(Point { x: upper, y });
            }
        }
        match row.candidate_estimate {
            Some(estimate) => {
                let Some(x) = percent(estimate, row.reference_estimate) else {
                    not_shared.push(format!("{}: reference estimate is 0", row.parameter));
                    continue;
                };
                candidate_series.points.push(Point { x, y });
                candidate_series.labels.push(row.parameter.clone());
                if let Some((lower, upper)) = row.candidate_interval {
                    if let (Some(lower), Some(upper)) = (
                        percent(lower, row.reference_estimate),
                        percent(upper, row.reference_estimate),
                    ) {
                        candidate_band.0.push(Point { x: lower, y });
                        candidate_band.1.push(Point { x: upper, y });
                    }
                }
            }
            None => not_shared.push(row.parameter.clone()),
        }
    }
    if let Some(definition) = interval_definition {
        if !reference_band.0.is_empty() {
            reference_series.uncertainty = Some(Band {
                definition: definition.to_string(),
                lower: reference_band.0,
                upper: reference_band.1,
            });
        }
        if !candidate_band.0.is_empty() {
            candidate_series.uncertainty = Some(Band {
                definition: definition.to_string(),
                lower: candidate_band.0,
                upper: candidate_band.1,
            });
        }
        spec.notes.push(format!("interval: {definition}"));
    } else {
        spec.notes.push("no interval declared".into());
    }
    if !not_shared.is_empty() {
        spec.notes.push(format!(
            "not estimated by {candidate}: {}",
            not_shared.join(", ")
        ));
    }
    spec.series.push(reference_series);
    spec.series.push(candidate_series);
    spec
}

/// One run's metric spectrum, as its uncertainty report states it.
#[derive(Debug, Clone, PartialEq)]
pub struct SpectrumRun {
    pub name: String,
    pub operator: String,
    pub chart: String,
    /// Any order; the plot sorts descending.
    pub eigenvalues: Vec<f64>,
    /// The null cutoff: the report's rank tolerance.
    pub rank_tolerance: f64,
    pub outcome: String,
}

/// The sorted eigenvalues of each run's metric on a log axis, one series per run, with the
/// null cutoff of each as a line and the operator and chart named in the title. A run whose
/// operator or chart differs from the first's is still drawn and its difference is a note:
/// the spectra are then not of one metric.
pub fn information_spectrum(runs: &[SpectrumRun], relative_tolerance: f64) -> PlotSpec {
    let title = match runs.first() {
        Some(first) => format!("{} · {}", first.operator, first.chart),
        None => "metric spectrum".into(),
    };
    let mut spec = PlotSpec::new(
        title,
        PlotKind::Spectrum,
        Axis::new("index (sorted)"),
        Axis {
            label: "eigenvalue".into(),
            unit: None,
            scale: AxisScale::Log10,
        },
    );
    spec.notes.push(format!(
        "null cutoff {relative_tolerance:e} of the largest eigenvalue"
    ));
    for run in runs {
        let mut values: Vec<f64> = run
            .eigenvalues
            .iter()
            .copied()
            .filter(|v| v.is_finite())
            .collect();
        values.sort_by(|a, b| b.partial_cmp(a).unwrap_or(std::cmp::Ordering::Equal));
        let below = values.iter().filter(|v| **v <= run.rank_tolerance).count();
        let nonpositive = values.iter().filter(|v| **v <= 0.0).count();
        spec.series.push(Series {
            name: run.name.clone(),
            role: SeriesRole::Eigenvalue,
            marker: Marker::Point,
            points: values
                .iter()
                .enumerate()
                .map(|(i, v)| Point { x: i as f64, y: *v })
                .collect(),
            labels: values
                .iter()
                .enumerate()
                .map(|(i, v)| format!("{} eigenvalue {i}: {v:.3e}", run.name))
                .collect(),
            uncertainty: None,
        });
        let last = values.len().saturating_sub(1) as f64;
        spec.series.push(Series {
            name: format!("{} null cutoff", run.name),
            role: SeriesRole::Other,
            marker: Marker::Line,
            points: vec![
                Point {
                    x: 0.0,
                    y: run.rank_tolerance,
                },
                Point {
                    x: last,
                    y: run.rank_tolerance,
                },
            ],
            labels: Vec::new(),
            uncertainty: None,
        });
        spec.notes.push(format!(
            "{}: {} of {} at or below the cutoff {:.3e}; {}{}",
            run.name,
            below,
            values.len(),
            run.rank_tolerance,
            run.outcome,
            if nonpositive > 0 {
                format!("; {nonpositive} not positive, off the log axis")
            } else {
                String::new()
            }
        ));
        if let Some(first) = runs.first() {
            if run.operator != first.operator || run.chart != first.chart {
                spec.notes.push(format!(
                    "{}: {} · {}, not the first run's metric",
                    run.name, run.operator, run.chart
                ));
            }
        }
    }
    spec
}

/// One subject's row of the differences.
#[derive(Debug, Clone, PartialEq)]
pub struct SubjectDifferenceRow {
    pub subject: String,
    /// Candidate minus reference, where both have a term.
    pub difference: Option<f64>,
    /// `evaluated`, `failed`, `no observations`, `not evaluated`: the row's standing in either
    /// result (a row is compared only when both evaluated it).
    pub status: String,
}

/// Every subject's difference of objective term as a bar, sorted by the difference's size
/// with the compared subjects first; a failed or observation-less subject is a bar of its own
/// series at zero height, so it stays in the picture and the count.
pub fn subject_term_differences(
    objective_name: &str,
    reference: &str,
    candidate: &str,
    rows: &[SubjectDifferenceRow],
) -> PlotSpec {
    let mut spec = PlotSpec::new(
        format!("{objective_name} subject terms: {candidate} − {reference}"),
        PlotKind::Bar,
        Axis::new("subject (sorted by |difference|)"),
        Axis::new("difference of objective term"),
    );
    let mut ordered: Vec<&SubjectDifferenceRow> = rows.iter().collect();
    ordered.sort_by(|a, b| match (a.difference, b.difference) {
        (Some(x), Some(y)) => y
            .abs()
            .partial_cmp(&x.abs())
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| a.subject.cmp(&b.subject)),
        (Some(_), None) => std::cmp::Ordering::Less,
        (None, Some(_)) => std::cmp::Ordering::Greater,
        (None, None) => a.subject.cmp(&b.subject),
    });
    let mut compared = Series {
        name: "compared".into(),
        role: SeriesRole::Observed,
        marker: Marker::Bar,
        points: Vec::new(),
        labels: Vec::new(),
        uncertainty: None,
    };
    let mut failed = Series {
        name: "failed".into(),
        role: SeriesRole::Failed,
        marker: Marker::Bar,
        points: Vec::new(),
        labels: Vec::new(),
        uncertainty: None,
    };
    let mut other = Series {
        name: "not compared".into(),
        role: SeriesRole::Excluded,
        marker: Marker::Bar,
        points: Vec::new(),
        labels: Vec::new(),
        uncertainty: None,
    };
    for (index, row) in ordered.iter().enumerate() {
        let x = index as f64;
        match (row.difference, row.status.as_str()) {
            (Some(difference), _) => {
                compared.points.push(Point { x, y: difference });
                compared
                    .labels
                    .push(format!("{}: {difference:+.4}", row.subject));
            }
            (None, "failed") => {
                failed.points.push(Point { x, y: 0.0 });
                failed.labels.push(format!("{}: failed", row.subject));
            }
            (None, status) => {
                other.points.push(Point { x, y: 0.0 });
                other.labels.push(format!("{}: {status}", row.subject));
            }
        }
    }
    spec.notes.push(format!(
        "{} subjects: {} compared, {} failed, {} not compared",
        rows.len(),
        compared.points.len(),
        failed.points.len(),
        other.points.len()
    ));
    spec.series.push(compared);
    if !failed.points.is_empty() {
        spec.series.push(failed);
    }
    if !other.points.is_empty() {
        spec.series.push(other);
    }
    spec
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn relative_differences_keep_unshared_parameters_as_a_note_and_name_the_interval() {
        let rows = [
            EstimateRow {
                parameter: "CL".into(),
                reference_estimate: 4.0,
                reference_interval: Some((3.0, 5.0)),
                candidate_estimate: Some(5.0),
                candidate_interval: Some((4.0, 6.0)),
            },
            EstimateRow {
                parameter: "SIGMA_ADD".into(),
                reference_estimate: 0.1,
                reference_interval: None,
                candidate_estimate: None,
                candidate_interval: None,
            },
        ];
        let spec = estimate_differences("a", "b", &rows, Some("draw quantiles 0.025 and 0.975"));
        assert_eq!(spec.series[0].points.len(), 2);
        assert_eq!(spec.series[1].points.len(), 1);
        assert_eq!(spec.series[1].points[0].x, 25.0);
        let band = spec.series[1].uncertainty.as_ref().unwrap();
        assert_eq!((band.lower[0].x, band.upper[0].x), (0.0, 50.0));
        assert!(spec
            .notes
            .iter()
            .any(|n| n == "interval: draw quantiles 0.025 and 0.975"));
        assert!(spec
            .notes
            .iter()
            .any(|n| n == "not estimated by b: SIGMA_ADD"));
        let none = estimate_differences("a", "b", &rows, None);
        assert!(none.series[0].uncertainty.is_none());
        assert!(none.notes.iter().any(|n| n == "no interval declared"));
    }

    #[test]
    fn a_zero_reference_estimate_is_a_note_and_an_empty_spectrum_has_a_plain_title() {
        let rows = [EstimateRow {
            parameter: "Z".into(),
            reference_estimate: 0.0,
            reference_interval: Some((-1.0, 1.0)),
            candidate_estimate: Some(0.5),
            candidate_interval: None,
        }];
        let spec = estimate_differences("a", "b", &rows, None);
        assert!(spec.series[1].points.is_empty());
        assert!(spec
            .notes
            .iter()
            .any(|n| n == "not estimated by b: Z: reference estimate is 0"));
        let empty = information_spectrum(&[], 1e-10);
        assert_eq!(empty.title, "metric spectrum");
        let negative = information_spectrum(
            &[SpectrumRun {
                name: "n".into(),
                operator: "o".into(),
                chart: "c".into(),
                eigenvalues: vec![-1.0, 2.0, f64::NAN],
                rank_tolerance: 2e-10,
                outcome: "regularized_indefinite".into(),
            }],
            1e-10,
        );
        assert!(negative
            .notes
            .iter()
            .any(|n| n.contains("1 not positive, off the log axis")));
    }

    #[test]
    fn a_spectrum_is_sorted_with_its_cutoff_and_a_different_metric_is_said() {
        let runs = [
            SpectrumRun {
                name: "a".into(),
                operator: "full observed Laplace Hessian".into(),
                chart: "log".into(),
                eigenvalues: vec![1e-9, 1.0, 100.0],
                rank_tolerance: 1e-8,
                outcome: "numerically_rank_deficient".into(),
            },
            SpectrumRun {
                name: "b".into(),
                operator: "expected block-product information".into(),
                chart: "log".into(),
                eigenvalues: vec![2.0, 1.0],
                rank_tolerance: 2e-10,
                outcome: "positive_definite".into(),
            },
        ];
        let spec = information_spectrum(&runs, 1e-10);
        assert_eq!(spec.kind, PlotKind::Spectrum);
        assert_eq!(spec.y.scale, AxisScale::Log10);
        assert_eq!(spec.series[0].points[0].y, 100.0);
        assert_eq!(spec.series[1].role, SeriesRole::Other);
        assert_eq!(spec.series[1].points[0].y, 1e-8);
        assert!(spec
            .notes
            .iter()
            .any(|n| n.starts_with("a: 1 of 3 at or below")));
        assert!(spec
            .notes
            .iter()
            .any(|n| n.contains("not the first run's metric")));
    }

    #[test]
    fn subject_bars_keep_failed_subjects_in_the_count_as_their_own_series() {
        let rows = [
            SubjectDifferenceRow {
                subject: "s1".into(),
                difference: Some(-0.5),
                status: "evaluated".into(),
            },
            SubjectDifferenceRow {
                subject: "s2".into(),
                difference: None,
                status: "failed".into(),
            },
            SubjectDifferenceRow {
                subject: "s3".into(),
                difference: Some(2.0),
                status: "evaluated".into(),
            },
            SubjectDifferenceRow {
                subject: "s4".into(),
                difference: None,
                status: "no observations".into(),
            },
        ];
        let spec = subject_term_differences("LaplaceContinuous", "a", "b", &rows);
        assert_eq!(spec.series.len(), 3);
        assert_eq!(spec.series[0].labels[0], "s3: +2.0000");
        assert_eq!(spec.series[1].role, SeriesRole::Failed);
        assert_eq!(spec.series[1].points[0].x, 2.0);
        assert_eq!(spec.series[2].labels[0], "s4: no observations");
        assert_eq!(
            spec.notes[0],
            "4 subjects: 2 compared, 1 failed, 1 not compared"
        );
    }
}
