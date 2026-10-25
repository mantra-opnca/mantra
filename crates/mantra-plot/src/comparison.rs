//! Plots of a comparison over attempts (issue #290, Stage 3 of `mantra ui`): parameter
//! estimates side by side as relative differences with the intervals their reports declare,
//! the metric spectra under their operator and chart with the null cutoff, and every subject's
//! objective-term difference with failed and observation-less subjects kept as their own
//! series. The inputs are the few values the plots read, filled by whoever holds the
//! comparison record; a comparison's names (attempt ids) are the series names.

use crate::{Axis, AxisScale, Band, Marker, PlotKind, PlotSpec, Point, Series, SeriesRole};

/// One side's estimate of one parameter, as the comparison reports it.
#[derive(Debug, Clone, PartialEq)]
pub struct EstimatePoint {
    pub estimate: f64,
    /// The report's standard deviation, in the parameter's own units.
    pub standard_deviation: Option<f64>,
    /// The interval the report declares (draw quantiles), where draws were taken.
    pub interval: Option<(f64, f64)>,
}

/// One parameter across the runs: the reference's estimate and one entry per candidate, in
/// the candidates' order, `None` where that candidate does not estimate it.
#[derive(Debug, Clone, PartialEq)]
pub struct EstimateRow {
    pub parameter: String,
    pub reference: EstimatePoint,
    pub candidates: Vec<Option<EstimatePoint>>,
}

/// The whiskers one side is drawn with.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Whisker {
    /// The report declares an interval for at least one parameter: those intervals, nothing
    /// for the parameters without one.
    Interval,
    /// No interval is declared: one standard deviation either side of the estimate, where
    /// the report states one. A standard deviation is a declared quantity; it is drawn and
    /// named as that, never as an interval.
    StandardDeviation,
    None,
}

/// Every candidate's estimates against the reference's, one row per parameter (y is the row
/// index, labelled with the parameter), one series per run with a whisker per point: the
/// interval its report declares where draws were taken (`interval_definition` names it), else
/// one standard deviation either side where the report states one
/// (`standard_deviation_definition` names the metric it comes from). The notes say which, and
/// name the sides where they differ. A parameter a candidate does not estimate is a note, not
/// a point.
///
/// The x axis is the difference from the reference in units of the reference's standard
/// deviation where the reference states one for every parameter: a covariance cell near zero
/// then takes the same axis as a clearance, and a difference reads at once against the
/// uncertainty. Where the reference states no standard deviation for some parameter, x is the
/// relative difference in percent of the reference estimate, and a parameter whose reference
/// estimate is zero is a note.
///
/// A row's runs sit on their own sub-rows (y is the row index plus a small offset per run,
/// within a third of a row either side), so their whiskers lie beside, not over, one another;
/// the row of a point is its y rounded.
pub fn estimate_differences(
    reference: &str,
    candidates: &[&str],
    rows: &[EstimateRow],
    interval_definition: Option<&str>,
    standard_deviation_definition: Option<&str>,
) -> PlotSpec {
    let title = match candidates {
        [one] => format!("estimates: {one} relative to {reference}"),
        _ => format!("estimates relative to {reference}"),
    };
    let standardized = !rows.is_empty()
        && rows.iter().all(|row| {
            row.reference
                .standard_deviation
                .is_some_and(|sd| sd.is_finite() && sd > 0.0)
        });
    let mut spec = PlotSpec::new(
        title,
        PlotKind::Scatter,
        if standardized {
            Axis {
                label: "difference from the reference".into(),
                unit: Some("reference sd".into()),
                scale: AxisScale::Linear,
            }
        } else {
            Axis {
                label: "relative difference".into(),
                unit: Some("%".into()),
                scale: AxisScale::Linear,
            }
        },
        Axis::new("parameter"),
    );
    // A value's x against the row's reference: in the reference's standard deviations, or in
    // percent of the reference estimate.
    // The difference, or why the row has none on this scale.
    let scaled = |value: f64, row: &EstimateRow| -> Result<f64, &'static str> {
        let base = row.reference.estimate;
        if !value.is_finite() {
            return Err("estimate is not finite");
        }
        if !base.is_finite() {
            return Err("reference estimate is not finite");
        }
        if standardized {
            let sd = row
                .reference
                .standard_deviation
                .ok_or("reference has no standard deviation")?;
            Ok((value - base) / sd)
        } else if base == 0.0 {
            Err("reference estimate is 0")
        } else {
            Ok(100.0 * (value - base) / base.abs())
        }
    };
    struct Side {
        series: Series,
        lower: Vec<Point>,
        upper: Vec<Point>,
        whisker: Whisker,
        not_shared: Vec<String>,
    }
    fn point_of(row: &EstimateRow, side: usize) -> Option<&EstimatePoint> {
        if side == 0 {
            Some(&row.reference)
        } else {
            row.candidates.get(side - 1).and_then(|c| c.as_ref())
        }
    }
    let mut sides: Vec<Side> = std::iter::once((reference, SeriesRole::Observed))
        .chain(candidates.iter().map(|c| (*c, SeriesRole::Estimate)))
        .enumerate()
        .map(|(index, (name, role))| {
            let points = rows.iter().filter_map(|row| point_of(row, index));
            let whisker = if points.clone().any(|p| p.interval.is_some()) {
                Whisker::Interval
            } else if points.clone().any(|p| p.standard_deviation.is_some()) {
                Whisker::StandardDeviation
            } else {
                Whisker::None
            };
            Side {
                series: Series {
                    name: name.to_string(),
                    role,
                    marker: Marker::Point,
                    points: Vec::new(),
                    labels: Vec::new(),
                    uncertainty: None,
                },
                lower: Vec::new(),
                upper: Vec::new(),
                whisker,
                not_shared: Vec::new(),
            }
        })
        .collect();
    let side_count = sides.len();
    let offset = |side_index: usize| -> f64 {
        (side_index as f64 - (side_count as f64 - 1.0) / 2.0) * (0.7 / side_count as f64)
    };
    for (index, row) in rows.iter().enumerate() {
        for (side_index, side) in sides.iter_mut().enumerate() {
            let y = index as f64 + offset(side_index);
            let point = match point_of(row, side_index) {
                Some(point) => point,
                None => {
                    side.not_shared.push(row.parameter.clone());
                    continue;
                }
            };
            let x = if side_index == 0 {
                0.0
            } else {
                match scaled(point.estimate, row) {
                    Ok(x) => x,
                    Err(why) => {
                        side.not_shared.push(format!("{}: {why}", row.parameter));
                        continue;
                    }
                }
            };
            side.series.points.push(Point { x, y });
            side.series.labels.push(row.parameter.clone());
            let bounds = match side.whisker {
                Whisker::Interval => point.interval,
                Whisker::StandardDeviation => point
                    .standard_deviation
                    .map(|sd| (point.estimate - sd, point.estimate + sd)),
                Whisker::None => None,
            };
            if let Some((lower, upper)) = bounds {
                if let (Ok(lower), Ok(upper)) = (scaled(lower, row), scaled(upper, row)) {
                    side.lower.push(Point { x: lower, y });
                    side.upper.push(Point { x: upper, y });
                }
            }
        }
    }
    let interval_words = interval_definition
        .unwrap_or("declared interval")
        .to_string();
    let standard_deviation_words = match standard_deviation_definition {
        Some(definition) => format!("±1 standard deviation, {definition}"),
        None => "±1 standard deviation".to_string(),
    };
    let named = |sides: &[&Side]| -> String {
        sides
            .iter()
            .map(|s| s.series.name.as_str())
            .collect::<Vec<_>>()
            .join(", ")
    };
    let with_intervals: Vec<&Side> = sides
        .iter()
        .filter(|s| s.whisker == Whisker::Interval)
        .collect();
    let with_standard_deviations: Vec<&Side> = sides
        .iter()
        .filter(|s| s.whisker == Whisker::StandardDeviation)
        .collect();
    let mixed = !with_intervals.is_empty() && !with_standard_deviations.is_empty();
    if !with_intervals.is_empty() {
        spec.notes.push(if mixed {
            format!("interval ({}): {interval_words}", named(&with_intervals))
        } else {
            format!("interval: {interval_words}")
        });
    }
    if !with_standard_deviations.is_empty() {
        spec.notes.push(if mixed {
            format!(
                "whiskers ({}): {standard_deviation_words}",
                named(&with_standard_deviations)
            )
        } else {
            format!("whiskers: {standard_deviation_words}")
        });
    }
    if with_intervals.is_empty() && with_standard_deviations.is_empty() {
        spec.notes
            .push("no interval or standard deviation declared".into());
    }
    for side in sides {
        let mut series = side.series;
        if !side.lower.is_empty() {
            series.uncertainty = Some(Band {
                definition: match side.whisker {
                    Whisker::Interval => interval_words.clone(),
                    _ => standard_deviation_words.clone(),
                },
                lower: side.lower,
                upper: side.upper,
            });
        }
        if !side.not_shared.is_empty() && series.role == SeriesRole::Estimate {
            spec.notes.push(format!(
                "not estimated by {}: {}",
                series.name,
                side.not_shared.join(", ")
            ));
        }
        spec.series.push(series);
    }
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

    fn point(estimate: f64, sd: Option<f64>, interval: Option<(f64, f64)>) -> EstimatePoint {
        EstimatePoint {
            estimate,
            standard_deviation: sd,
            interval,
        }
    }

    #[test]
    fn relative_differences_keep_unshared_parameters_as_a_note_and_name_the_interval() {
        let rows = [
            EstimateRow {
                parameter: "CL".into(),
                reference: point(4.0, Some(0.4), Some((3.0, 5.0))),
                candidates: vec![Some(point(5.0, Some(0.5), Some((4.0, 6.0))))],
            },
            EstimateRow {
                parameter: "SIGMA_ADD".into(),
                reference: point(0.1, None, None),
                candidates: vec![None],
            },
        ];
        let spec = estimate_differences(
            "a",
            &["b"],
            &rows,
            Some("draw quantiles 0.025 and 0.975"),
            None,
        );
        assert_eq!(spec.title, "estimates: b relative to a");
        // SIGMA_ADD's reference states no standard deviation: the axis is percent.
        assert_eq!(spec.x.unit.as_deref(), Some("%"));
        assert_eq!(spec.series[0].points.len(), 2);
        assert_eq!(spec.series[1].points.len(), 1);
        assert_eq!(spec.series[1].points[0].x, 25.0);
        // The interval, not the standard deviation, where both are declared.
        let band = spec.series[1].uncertainty.as_ref().unwrap();
        assert_eq!((band.lower[0].x, band.upper[0].x), (0.0, 50.0));
        assert_eq!(band.definition, "draw quantiles 0.025 and 0.975");
        assert!(spec
            .notes
            .iter()
            .any(|n| n == "interval: draw quantiles 0.025 and 0.975"));
        assert!(spec
            .notes
            .iter()
            .any(|n| n == "not estimated by b: SIGMA_ADD"));
        // The reference's second parameter has no interval: no whisker there, and no standard
        // deviation drawn in its place.
        assert_eq!(spec.series[0].uncertainty.as_ref().unwrap().lower.len(), 1);
    }

    #[test]
    fn a_standard_deviation_is_a_whisker_named_as_one_and_never_an_interval() {
        let rows = [EstimateRow {
            parameter: "CL".into(),
            reference: point(4.0, Some(0.4), None),
            candidates: vec![
                Some(point(5.0, Some(1.0), None)),
                Some(point(3.0, None, None)),
            ],
        }];
        let spec = estimate_differences(
            "a",
            &["b", "c"],
            &rows,
            None,
            Some("full_observed_laplace_hessian · model_declared_product"),
        );
        assert_eq!(spec.title, "estimates relative to a");
        assert_eq!(spec.series.len(), 3);
        // The reference states a standard deviation for every parameter: x is in units of it,
        // so the reference's own whisker is one either side.
        assert_eq!(spec.x.unit.as_deref(), Some("reference sd"));
        assert_eq!(spec.series[1].points[0].x, 2.5);
        let a = spec.series[0].uncertainty.as_ref().unwrap();
        assert!((a.lower[0].x + 1.0).abs() < 1e-9 && (a.upper[0].x - 1.0).abs() < 1e-9);
        // Each run on its own sub-row of the parameter's row.
        let ys: Vec<f64> = spec.series.iter().map(|s| s.points[0].y).collect();
        assert!(ys.windows(2).all(|w| w[0] < w[1]), "{ys:?}");
        assert!(
            ys.iter().all(|y| y.abs() < 0.5 && y.round() == 0.0),
            "{ys:?}"
        );
        assert_eq!(
            a.definition,
            "±1 standard deviation, full_observed_laplace_hessian · model_declared_product"
        );
        let b = spec.series[1].uncertainty.as_ref().unwrap();
        assert_eq!((b.lower[0].x, b.upper[0].x), (0.0, 5.0));
        assert!(
            spec.series[2].uncertainty.is_none(),
            "c states no standard deviation"
        );
        assert_eq!(spec.series[2].points[0].x, -2.5);
        assert!(spec.notes.iter().any(|n| n
            == "whiskers: ±1 standard deviation, full_observed_laplace_hessian · model_declared_product"));
        assert!(!spec.notes.iter().any(|n| n.contains("interval")));

        // Nothing declared on any side.
        let bare = [EstimateRow {
            parameter: "CL".into(),
            reference: point(4.0, None, None),
            candidates: vec![Some(point(5.0, None, None))],
        }];
        let none = estimate_differences("a", &["b"], &bare, None, None);
        assert_eq!(
            none.x.unit.as_deref(),
            Some("%"),
            "no standard deviation to scale by"
        );
        assert_eq!(none.series[1].points[0].x, 25.0);
        assert!(none.series.iter().all(|s| s.uncertainty.is_none()));
        assert!(none
            .notes
            .iter()
            .any(|n| n == "no interval or standard deviation declared"));

        // One side with draws and one without: each side's whisker is named with the side.
        let mixed = [EstimateRow {
            parameter: "CL".into(),
            reference: point(4.0, Some(0.4), Some((3.6, 4.4))),
            candidates: vec![Some(point(5.0, Some(1.0), None))],
        }];
        let spec = estimate_differences("a", &["b"], &mixed, Some("draw quantiles"), Some("m"));
        assert!(spec
            .notes
            .iter()
            .any(|n| n == "interval (a): draw quantiles"));
        assert!(spec
            .notes
            .iter()
            .any(|n| n == "whiskers (b): ±1 standard deviation, m"));
        assert_eq!(
            spec.series[1].uncertainty.as_ref().unwrap().definition,
            "±1 standard deviation, m"
        );
    }

    #[test]
    fn a_zero_reference_estimate_is_a_note_and_an_empty_spectrum_has_a_plain_title() {
        let rows = [EstimateRow {
            parameter: "Z".into(),
            reference: point(0.0, None, Some((-1.0, 1.0))),
            candidates: vec![Some(point(0.5, None, None))],
        }];
        let spec = estimate_differences("a", &["b"], &rows, None, None);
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
