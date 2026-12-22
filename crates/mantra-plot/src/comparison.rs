//! Plots of a comparison over attempts (issue #290, Stage 3 of `mantra ui`): parameter
//! estimates side by side as relative differences with the intervals their reports declare,
//! the metric spectra under their operator and chart with the null cutoff, and every subject's
//! objective-term difference with failed and observation-less subjects kept as their own
//! series. The inputs are the few values the plots read, filled by whoever holds the
//! comparison record; a comparison's names (attempt ids) are the series names.

use crate::{
    builder, Figure, Geom, IntervalDefinition, Scale, SeriesData, SeriesInterval, SeriesRole,
    Transform,
};
use mantra_fit::metric_spectrum::EigenvalueSign;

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
) -> Figure {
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
    let mut spec = Figure::new(
        title,
        if standardized {
            Scale::continuous("difference from the reference")
                .with_unit(Some("reference sd".into()))
        } else {
            Scale::continuous("relative difference").with_unit(Some("%".into()))
        },
        Scale::continuous("parameter"),
    );
    builder::stamp(&mut spec, "estimate_differences");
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
        series: SeriesData,
        lower: Vec<Option<f64>>,
        upper: Vec<Option<f64>>,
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
                series: SeriesData::new(name, role, Geom::Point),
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
            side.series.push_labeled(x, y, row.parameter.clone());
            let bounds = match side.whisker {
                Whisker::Interval => point.interval,
                Whisker::StandardDeviation => point
                    .standard_deviation
                    .map(|sd| (point.estimate - sd, point.estimate + sd)),
                Whisker::None => None,
            };
            let (mut lower_x, mut upper_x) = (None, None);
            if let Some((lower, upper)) = bounds {
                if let (Ok(lower), Ok(upper)) = (scaled(lower, row), scaled(upper, row)) {
                    lower_x = lower.is_finite().then_some(lower);
                    upper_x = upper.is_finite().then_some(upper);
                }
            }
            side.lower.push(lower_x);
            side.upper.push(upper_x);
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
        if side.lower.iter().any(Option::is_some) {
            let (description, source) = match side.whisker {
                Whisker::Interval => (interval_words.clone(), "declared interval"),
                _ => (standard_deviation_words.clone(), "standard deviation"),
            };
            series.interval = Some(SeriesInterval {
                definition: IntervalDefinition {
                    source: Some(source.into()),
                    ..IntervalDefinition::described(description)
                },
                xmin: Some(side.lower),
                xmax: Some(side.upper),
                ymin: None,
                ymax: None,
            });
        }
        if !side.not_shared.is_empty() && series.role == SeriesRole::Estimate {
            spec.notes.push(format!(
                "not estimated by {}: {}",
                series.name,
                side.not_shared.join(", ")
            ));
        }
        spec.push_series(series);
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
    /// The report's class of each eigenvalue, in `eigenvalues`' order; empty where the artifact
    /// records only the rank. An observed Hessian's direction is classed by its reference, so its
    /// own eigenvalue does not say its class (issue #456).
    pub signs: Vec<EigenvalueSign>,
    /// The directions the report resolves as positive.
    pub numerical_rank: usize,
    /// The null cutoff: the report's rank tolerance.
    pub rank_tolerance: f64,
    pub outcome: String,
}

/// What a report says of the directions it does not resolve as positive, never recounted from the
/// eigenvalues where it says it.
fn unresolved_directions(run: &SpectrumRun) -> String {
    let total = run.eigenvalues.len();
    if run.signs.len() != total {
        return format!(
            "{} of {total} directions not resolved as positive at the cutoff {:.3e}",
            total.saturating_sub(run.numerical_rank),
            run.rank_tolerance
        );
    }
    let count = |sign| run.signs.iter().filter(|s| **s == sign).count();
    let mut text = format!(
        "{} of {total} directions null at the cutoff {:.3e}",
        count(EigenvalueSign::NumericallyZero),
        run.rank_tolerance
    );
    for (sign, word) in [
        (EigenvalueSign::Negative, "negative"),
        (EigenvalueSign::Indeterminate, "indeterminate"),
    ] {
        if count(sign) > 0 {
            text.push_str(&format!(", {} {word}", count(sign)));
        }
    }
    text
}

/// The sorted eigenvalues of each run's metric on a log axis, one series per run, with the
/// null cutoff of each as a line and the operator and chart named in a note. The directions a
/// report classes as numerically zero are a series of their own, wherever their stored eigenvalue
/// lies. A run whose operator or chart differs from the first's is still drawn and its difference
/// is a note: the spectra are then not of one metric.
pub fn information_spectrum(runs: &[SpectrumRun], relative_tolerance: f64) -> Figure {
    let mut spec = Figure::new(
        "Metric spectrum",
        Scale::continuous("index (sorted)"),
        Scale::continuous("eigenvalue").with_transform(Transform::Log10),
    );
    builder::stamp(&mut spec, "information_spectrum");
    if let Some(first) = runs.first() {
        spec.notes
            .push(format!("{} · {}", first.operator, first.chart));
    }
    spec.notes.push(format!(
        "null cutoff {relative_tolerance:e} of the largest eigenvalue"
    ));
    for run in runs {
        let mut values: Vec<(f64, Option<EigenvalueSign>)> = run
            .eigenvalues
            .iter()
            .enumerate()
            .map(|(i, v)| (*v, run.signs.get(i).copied()))
            .filter(|(v, _)| v.is_finite())
            .collect();
        values.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
        let nonpositive = values.iter().filter(|(v, _)| *v <= 0.0).count();
        let is_null =
            |sign: &Option<EigenvalueSign>| *sign == Some(EigenvalueSign::NumericallyZero);
        let null_above = values
            .iter()
            .filter(|(v, sign)| is_null(sign) && *v > run.rank_tolerance)
            .count();
        let mut eigenvalues =
            SeriesData::new(run.name.clone(), SeriesRole::Eigenvalue, Geom::Point);
        let mut nulls = SeriesData::new(
            format!("{} numerically zero", run.name),
            SeriesRole::Eigenvalue,
            Geom::Point,
        );
        for (i, (v, sign)) in values.iter().enumerate() {
            if is_null(sign) {
                nulls.push_labeled(
                    i as f64,
                    *v,
                    format!("{} eigenvalue {i}: {v:.3e}, numerically zero", run.name),
                );
            } else {
                eigenvalues.push_labeled(
                    i as f64,
                    *v,
                    format!("{} eigenvalue {i}: {v:.3e}", run.name),
                );
            }
        }
        spec.push_series(eigenvalues);
        let last = values.len().saturating_sub(1) as f64;
        spec.push_series(
            SeriesData::new(
                format!("{} null cutoff", run.name),
                SeriesRole::Other,
                Geom::Line,
            )
            .points(&[(0.0, run.rank_tolerance), (last, run.rank_tolerance)]),
        );
        if values.iter().any(|(_, sign)| is_null(sign)) {
            spec.push_series(nulls);
        }
        spec.notes.push(format!(
            "{}: {}; {}{}",
            run.name,
            unresolved_directions(run),
            run.outcome,
            if nonpositive > 0 {
                format!("; {nonpositive} not positive, off the log axis")
            } else {
                String::new()
            }
        ));
        if null_above > 0 {
            spec.notes.push(format!(
                "{}: {null_above} null with a stored eigenvalue above the cutoff: the report \
                 classes a direction by its reference, not by that eigenvalue",
                run.name
            ));
        }
        let non_finite = run.eigenvalues.len() - values.len();
        if non_finite > 0 {
            spec.notes.push(format!(
                "{}: {non_finite} of {} eigenvalues are not finite and are not drawn",
                run.name,
                run.eigenvalues.len()
            ));
        }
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
) -> Figure {
    let mut spec = Figure::new(
        format!("{objective_name} subject terms: {candidate} − {reference}"),
        Scale::continuous("subject (sorted by |difference|)"),
        Scale::continuous("difference of objective term"),
    );
    builder::stamp(&mut spec, "subject_term_differences");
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
    let mut compared = SeriesData::new(
        "compared",
        SeriesRole::Observed,
        Geom::Bar {
            baseline: 0.0,
            width: None,
        },
    );
    let mut failed = SeriesData::new(
        "failed",
        SeriesRole::Failed,
        Geom::Bar {
            baseline: 0.0,
            width: None,
        },
    );
    let mut other = SeriesData::new(
        "not compared",
        SeriesRole::Excluded,
        Geom::Bar {
            baseline: 0.0,
            width: None,
        },
    );
    for (index, row) in ordered.iter().enumerate() {
        let x = index as f64;
        match (row.difference, row.status.as_str()) {
            (Some(difference), _) => {
                compared.push_labeled(x, difference, format!("{}: {difference:+.4}", row.subject));
            }
            (None, "failed") => {
                failed.push_labeled(x, 0.0, format!("{}: failed", row.subject));
            }
            (None, status) => {
                other.push_labeled(x, 0.0, format!("{}: {status}", row.subject));
            }
        }
    }
    spec.notes.push(format!(
        "{} subjects: {} compared, {} failed, {} not compared",
        rows.len(),
        compared.len(),
        failed.len(),
        other.len()
    ));
    spec.push_series(compared);
    if !failed.is_empty() {
        spec.push_series(failed);
    }
    if !other.is_empty() {
        spec.push_series(other);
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
        let spec = crate::flat(&estimate_differences(
            "a",
            &["b"],
            &rows,
            Some("draw quantiles 0.025 and 0.975"),
            None,
        ));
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
        let spec = crate::flat(&estimate_differences(
            "a",
            &["b", "c"],
            &rows,
            None,
            Some("full_observed_laplace_hessian · model_declared_product"),
        ));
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
        let none = crate::flat(&estimate_differences("a", &["b"], &bare, None, None));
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
        let spec = crate::flat(&estimate_differences(
            "a",
            &["b"],
            &mixed,
            Some("draw quantiles"),
            Some("m"),
        ));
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
    fn a_zero_reference_estimate_is_a_note_and_an_empty_spectrum_has_the_same_title() {
        let rows = [EstimateRow {
            parameter: "Z".into(),
            reference: point(0.0, None, Some((-1.0, 1.0))),
            candidates: vec![Some(point(0.5, None, None))],
        }];
        let spec = crate::flat(&estimate_differences("a", &["b"], &rows, None, None));
        assert!(spec.series[1].points.is_empty());
        assert!(spec
            .notes
            .iter()
            .any(|n| n == "not estimated by b: Z: reference estimate is 0"));
        let empty = crate::flat(&information_spectrum(&[], 1e-10));
        assert_eq!(empty.title, "Metric spectrum");
        let negative = crate::flat(&information_spectrum(
            &[SpectrumRun {
                name: "n".into(),
                operator: "o".into(),
                chart: "c".into(),
                eigenvalues: vec![-1.0, 2.0, f64::NAN],
                signs: vec![],
                numerical_rank: 1,
                rank_tolerance: 2e-10,
                outcome: "regularized_indefinite".into(),
            }],
            1e-10,
        ));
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
                signs: vec![],
                numerical_rank: 2,
                rank_tolerance: 1e-8,
                outcome: "numerically_rank_deficient".into(),
            },
            SpectrumRun {
                name: "b".into(),
                operator: "expected block-product information".into(),
                chart: "log".into(),
                eigenvalues: vec![2.0, 1.0],
                signs: vec![],
                numerical_rank: 2,
                rank_tolerance: 2e-10,
                outcome: "positive_definite".into(),
            },
        ];
        let spec = crate::flat(&information_spectrum(&runs, 1e-10));
        assert_eq!(spec.y.scale, crate::v1alpha1::AxisScale::Log10);
        assert_eq!(spec.series[0].points[0].y, 100.0);
        assert_eq!(spec.series[1].role, SeriesRole::Other);
        assert_eq!(spec.series[1].points[0].y, 1e-8);
        assert!(spec
            .notes
            .iter()
            .any(|n| n.starts_with("a: 1 of 3 directions not resolved")));
        assert!(spec
            .notes
            .iter()
            .any(|n| n.contains("not the first run's metric")));
    }

    /// Issue #456: a direction its reference classes as null, stored above the cutoff, is counted
    /// and marked as null, and the figure says why its point is above the line.
    #[test]
    fn a_null_direction_stored_above_the_cutoff_is_counted_and_marked_null() {
        use EigenvalueSign::{NumericallyZero, Positive};
        let run = SpectrumRun {
            name: "parameter-uncertainty".into(),
            operator: "full observed Laplace Hessian".into(),
            chart: "a long chart description ".repeat(8),
            eigenvalues: vec![1.974e-6, 3.0, 1374.0],
            signs: vec![NumericallyZero, Positive, Positive],
            numerical_rank: 2,
            rank_tolerance: 1.374e-7,
            outcome: "rank deficient, covariance set by the ridge".into(),
        };
        let spec = crate::flat(&information_spectrum(&[run], 1e-10));
        assert_eq!(spec.title, "Metric spectrum");
        let has = |text: &str| spec.notes.iter().any(|n| n.contains(text));
        assert!(has("1 of 3 directions null at the cutoff 1.374e-7"));
        assert!(has("1 null with a stored eigenvalue above the cutoff"));
        assert_eq!(spec.series[0].points.len(), 2);
        assert_eq!(
            spec.series[2].name,
            "parameter-uncertainty numerically zero"
        );
        assert_eq!(spec.series[2].points[0].y, 1.974e-6);
        assert_eq!(spec.series[2].points[0].x, 2.0);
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
        let spec = crate::flat(&subject_term_differences(
            "LaplaceContinuous",
            "a",
            "b",
            &rows,
        ));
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
