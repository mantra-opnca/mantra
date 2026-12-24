//! Figures of a parameter uncertainty report (issue #87, slice 2): the estimates with their
//! intervals (a forest), the correlation of the estimates, and the metric's spectrum. Every
//! interval carries its definition, its scale and the report's qualification: an interval from a
//! ridged or otherwise unqualified covariance is drawn and labelled unqualified, never as a
//! qualified one.

use crate::comparison::{information_spectrum, SpectrumRun};
use crate::distribution::correlation_scale;
use crate::forest::{ForestRequest, ForestRow, ItemAxes, RowDensity};
use crate::source::{QualifiedEstimate, QualifiedEstimateSource};
use crate::GroupLayout;
use crate::{
    builder, Column, ColumnRole, DataTable, Figure, Geom, IntervalDefinition, Layer, Mapping,
    Qualification, ReferenceLine, Scale, SeriesRole, SourceRef, StatRecord, Transform,
};
use mantra_fit::metric_spectrum::MetricOutcome;
use mantra_fit::uncertainty::{ParameterUncertaintyReport, UncertaintyQualification};
use std::collections::BTreeMap;

/// Which scale an interval is formed on.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IntervalScale {
    /// The natural parameter: estimate ± z SD, the SD by the delta method.
    Natural,
    /// The chart coordinate the covariance is formed in (log for a positive parameter).
    Chart,
}

fn outcome_word(outcome: &MetricOutcome) -> &'static str {
    match outcome {
        MetricOutcome::PositiveDefinite => "positive definite",
        MetricOutcome::RegularizedRankDeficient => "rank deficient, covariance set by the ridge",
        MetricOutcome::RegularizedIndefinite => "indefinite, covariance set by the ridge",
        MetricOutcome::RegularizedIllConditioned => "ill-conditioned, covariance set by the ridge",
        MetricOutcome::RegularizedIndeterminate => "indeterminate, covariance set by the ridge",
    }
}

/// The report's qualification as an interval's: the reasons it is not qualified, named.
pub fn qualification_of(q: &UncertaintyQualification) -> Qualification {
    if q.qualified {
        return Qualification::Qualified;
    }
    let mut reasons = Vec::new();
    if q.metric != MetricOutcome::PositiveDefinite {
        reasons.push(format!("metric {}", outcome_word(&q.metric)));
    }
    if !q.fit.converged {
        reasons.push("the fit did not converge".into());
    }
    if q.fit.failed_subjects > 0 {
        reasons.push(format!("{} subjects failed", q.fit.failed_subjects));
    }
    if !q.fit.boundary_diagnostics.is_empty() {
        reasons.push(format!(
            "{} boundary diagnostics",
            q.fit.boundary_diagnostics.len()
        ));
    }
    if let Some(draws) = &q.draws {
        if !draws.failure_fraction_adequate {
            reasons.push(format!(
                "{:.0}% of draws failed",
                100.0 * draws.failure_fraction
            ));
        }
    }
    if let Some(d) = &q.d_ofv {
        if !d.cdf_adequate {
            reasons.push("the dOFV distribution is not chi-square".into());
        }
    }
    if reasons.is_empty() {
        reasons.push("the report is not qualified".into());
    }
    Qualification::Unqualified {
        reason: reasons.join("; "),
    }
}

/// The metric's kind as the report writes it (`observed_laplace_hessian`).
fn metric_kind<T: serde::Serialize>(kind: &T) -> String {
    serde_json::to_value(kind)
        .ok()
        .and_then(|v| v.as_str().map(str::to_string))
        .unwrap_or_else(|| "metric".into())
}

/// One run's report, named.
pub struct NamedReport<'a> {
    pub name: String,
    pub report: &'a ParameterUncertaintyReport,
    pub source: Option<SourceRef>,
}

/// A set of reports offering their estimates with `level` Wald intervals on one scale: the
/// adapter from the uncertainty report to the [`QualifiedEstimateSource`] capability.
pub struct ReportEstimates<'a> {
    pub runs: &'a [NamedReport<'a>],
    pub level: f64,
    pub scale: IntervalScale,
}

impl QualifiedEstimateSource for ReportEstimates<'_> {
    fn estimates(&self) -> Vec<QualifiedEstimate> {
        let z = mantra_engine::diagnostics::standard_normal_quantile(0.5 + self.level / 2.0);
        let mut out = Vec::new();
        for run in self.runs {
            let p = &run.report.provenance;
            let definition = IntervalDefinition {
                description: format!(
                    "{:.0}% Wald interval on the {} ({}; {})",
                    100.0 * self.level,
                    match self.scale {
                        IntervalScale::Natural => "natural scale, SD by the delta method",
                        IntervalScale::Chart => "chart coordinate",
                    },
                    metric_kind(&p.metric.kind),
                    p.covariance_approximation
                ),
                source: Some(format!("parameter uncertainty report ({})", p.chart)),
                level: Some(self.level),
                scale: Some(match self.scale {
                    IntervalScale::Natural => "natural".into(),
                    IntervalScale::Chart => p.chart.clone(),
                }),
                qualification: qualification_of(&run.report.qualification),
            };
            for summary in &run.report.parameter_summaries {
                let s = match self.scale {
                    IntervalScale::Natural => Some(&summary.natural),
                    IntervalScale::Chart => summary.coordinate.as_ref(),
                };
                let Some(s) = s else { continue };
                let half = s
                    .standard_deviation
                    .filter(|sd| sd.is_finite())
                    .map(|sd| z * sd);
                out.push(QualifiedEstimate {
                    run: run.name.clone(),
                    parameter: summary.descriptor.parameter.clone(),
                    estimate: s.estimate,
                    interval: half.map(|h| (s.estimate - h, s.estimate + h)),
                    definition: definition.clone(),
                });
            }
        }
        out
    }
}

/// How a forest of uncertainty reports is drawn.
#[derive(Debug, Clone, PartialEq)]
pub struct ModelForest {
    pub level: f64,
    pub scale: IntervalScale,
    /// Each run's estimates divided by this run's (one log axis, a reference at one); otherwise a
    /// panel per parameter on its own axis.
    pub relative_to: Option<String>,
    /// The distribution behind each estimate above it: the report's successful parameter draws
    /// (natural scale), else the normal its Wald interval implies.
    pub half_eye: bool,
    pub layout: GroupLayout,
}

/// The estimates of every run with a `level` Wald interval (see [`crate::forest`]): a panel per
/// parameter with the runs as rows, or, relative to one run, every parameter a row on one ratio
/// axis with the runs side by side (or in panels). A parameter a run does not estimate is a
/// note. A ratio divides by the reference run's point estimate: its own uncertainty is not in the
/// interval, and the definition says so.
pub fn forest(title: &str, runs: &[NamedReport], request: &ModelForest) -> Result<Figure, String> {
    let estimates = ReportEstimates {
        runs,
        level: request.level,
        scale: request.scale,
    }
    .estimates();
    let z = mantra_engine::diagnostics::standard_normal_quantile(0.5 + request.level / 2.0);
    let mut rows: Vec<ForestRow> = Vec::new();
    for e in &estimates {
        let run = runs
            .iter()
            .find(|r| r.name == e.run)
            .expect("an estimate's run");
        let density = request
            .half_eye
            .then(|| draws_of(run, &e.parameter, request.scale))
            .flatten()
            .or_else(|| {
                e.interval.map(|(lo, hi)| RowDensity::ImpliedNormal {
                    mean: e.estimate,
                    standard_deviation: (hi - lo) / (2.0 * z),
                })
            });
        rows.push(ForestRow {
            item: e.parameter.clone(),
            series: e.run.clone(),
            panel: None,
            estimate: e.estimate,
            interval: e.interval,
            definition: e.definition.clone(),
            density,
        });
    }
    let mut notes = Vec::new();
    let value = match &request.relative_to {
        None => {
            let label = match request.scale {
                IntervalScale::Natural => "estimate",
                IntervalScale::Chart => "estimate (chart coordinate)",
            };
            Scale::continuous(label)
        }
        Some(reference) => {
            if !runs.iter().any(|r| &r.name == reference) {
                return Err(format!(
                    "no run is named `{reference}` (the runs are {})",
                    runs.iter()
                        .map(|r| r.name.as_str())
                        .collect::<Vec<_>>()
                        .join(", ")
                ));
            }
            let base: BTreeMap<String, f64> = rows
                .iter()
                .filter(|r| &r.series == reference)
                .map(|r| (r.item.clone(), r.estimate))
                .collect();
            let mut relative = Vec::new();
            let mut undivided: Vec<String> = Vec::new();
            for mut r in rows {
                let Some(b) = base
                    .get(&r.item)
                    .copied()
                    .filter(|b| b.is_finite() && *b != 0.0)
                else {
                    if !undivided.contains(&r.item) {
                        undivided.push(r.item.clone());
                    }
                    continue;
                };
                r.estimate /= b;
                r.interval = r.interval.map(|(lo, hi)| {
                    let (a, c) = (lo / b, hi / b);
                    (a.min(c), a.max(c))
                });
                r.density = r.density.map(|d| match d {
                    RowDensity::Draws {
                        values,
                        description,
                    } => RowDensity::Draws {
                        values: values.iter().map(|v| v / b).collect(),
                        description,
                    },
                    RowDensity::ImpliedNormal {
                        mean,
                        standard_deviation,
                    } => RowDensity::ImpliedNormal {
                        mean: mean / b,
                        standard_deviation: standard_deviation / b.abs(),
                    },
                });
                r.definition.description = format!(
                    "{}, divided by {reference}'s estimate (its own uncertainty not included)",
                    r.definition.description
                );
                r.definition.scale = Some(format!("ratio to {reference}"));
                relative.push(r);
            }
            rows = relative;
            if !undivided.is_empty() {
                notes.push(format!(
                    "not drawn, {reference} having no non-zero estimate to divide by: {}",
                    undivided.join(", ")
                ));
            }
            let positive = rows.iter().all(|r| r.estimate > 0.0);
            let scale = Scale::continuous(format!("estimate relative to {reference}"));
            if positive {
                scale.with_transform(Transform::Log10)
            } else {
                scale
            }
        }
    };
    let mut forest_request = ForestRequest::new(value);
    forest_request.items = if request.relative_to.is_some() {
        ItemAxes::Shared
    } else {
        ItemAxes::PerItem
    };
    forest_request.layout = request.layout;
    forest_request.half_eye = request.half_eye;
    forest_request.reference = request.relative_to.as_ref().map(|_| 1.0);
    let mut figure =
        crate::forest::forest(title, &rows, &forest_request).map_err(|e| e.to_string())?;
    figure.notes.extend(notes);
    for run in runs {
        if let Some(source) = &run.source {
            figure.provenance.sources.push(source.clone());
        }
    }
    if let [only] = runs {
        figure.provenance.model_semantic_hash = Some(only.report.fitted_model_hash.clone());
        figure.provenance.objective = Some(only.report.provenance.metric.objective.clone());
    }
    Ok(figure)
}

/// A run's successful parameter draws of one parameter on the natural scale; none on a chart
/// scale (the draws' coordinates are not kept by parameter) or with fewer than two.
fn draws_of(run: &NamedReport, parameter: &str, scale: IntervalScale) -> Option<RowDensity> {
    if scale != IntervalScale::Natural {
        return None;
    }
    let report = run.report;
    let j = report
        .parameters
        .iter()
        .position(|p| p.parameter == parameter)?;
    let values: Vec<f64> = report
        .draws
        .iter()
        .filter(|d| d.status == mantra_types::Status::Ok)
        .filter_map(|d| d.natural_values.as_ref().and_then(|v| v.get(j).copied()))
        .filter(|v| v.is_finite())
        .collect();
    (values.len() >= 2).then(|| RowDensity::Draws {
        description: format!(
            "{} parameter draws of {} ({} of {} requested succeeded)",
            values.len(),
            run.name,
            report.counts.successful,
            report.counts.requested
        ),
        values,
    })
}

/// The correlation of the estimates on the natural scale as a ranked list of pairs: each pair
/// once (the matrix is symmetric and its diagonal is one), from the highest r to the lowest, a
/// stem from zero to r
/// with the dot coloured by r on [-1, 1] and r printed beside it. Pairs with |r| below
/// `minimum_abs` are counted in a note, never silently left out; a pair with no correlation is
/// named.
pub fn correlation(
    title: &str,
    report: &ParameterUncertaintyReport,
    minimum_abs: f64,
) -> Option<Figure> {
    let matrix = &report.natural_matrix_summary;
    let values = matrix.correlation.as_ref()?;
    let names = &matrix.parameters;
    let mut pairs: Vec<(String, f64)> = Vec::new();
    let mut undefined = Vec::new();
    for i in 0..names.len() {
        for j in 0..i {
            let label = format!("{} / {}", names[i], names[j]);
            match values[i][j].filter(|v| v.is_finite()) {
                Some(r) => pairs.push((label, r)),
                None => undefined.push(label),
            }
        }
    }
    let total = pairs.len() + undefined.len();
    // From the highest correlation to the lowest, signed: one ranking from +1 to -1.
    pairs.sort_by(|a, b| {
        b.1.partial_cmp(&a.1)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| a.0.cmp(&b.0))
    });
    let hidden = pairs.iter().filter(|(_, r)| r.abs() < minimum_abs).count();
    pairs.retain(|(_, r)| r.abs() >= minimum_abs);
    let levels: Vec<String> = pairs.iter().map(|(l, _)| l.clone()).collect();
    let mut figure = Figure::new(
        title,
        Scale::Continuous {
            reverse: false,
            label: "correlation".into(),
            unit: None,
            transform: crate::Transform::Linear,
            limits: Some([-1.0, 1.0]),
            breaks: Some(vec![-1.0, -0.5, 0.0, 0.5, 1.0]),
            numbers: None,
        },
        Scale::Discrete {
            label: "".into(),
            levels: levels.clone(),
        },
    );
    builder::stamp(&mut figure, "correlation");
    let rows = pairs.len();
    let codes: Vec<Option<u32>> = (0..rows as u32).map(Some).collect();
    figure.tables.push(
        DataTable::new("pairs")
            .with(Column::category("pair", levels.clone(), codes))
            .with(Column::finite("zero", vec![0.0; rows]))
            .with(Column::finite("r", pairs.iter().map(|(_, r)| *r)))
            .with(Column::finite(
                "label_offset",
                pairs
                    .iter()
                    .map(|(_, r)| if *r >= 0.0 { 0.06 } else { -0.06 }),
            ))
            .with(Column::text(
                "value",
                ColumnRole::Label,
                pairs.iter().map(|(_, r)| Some(format!("{r:.2}"))).collect(),
            )),
    );
    let stat = StatRecord {
        transform: "correlation_pairs".into(),
        algorithm: Some(
            "each off-diagonal pair of the natural-scale correlation matrix once, from the highest r to the lowest"
                .into(),
        ),
        parameters: BTreeMap::from([
            ("method".to_string(), serde_json::json!(matrix.method)),
            ("minimum_abs".to_string(), serde_json::json!(minimum_abs)),
            ("pairs".to_string(), serde_json::json!(total)),
        ]),
        source_table: None,
    };
    let mut stems = Layer::new("l0", "correlation", SeriesRole::Distribution, Geom::Segment);
    stems.table = Some("pairs".into());
    stems.mapping = Mapping {
        x: Some("zero".into()),
        y: Some("pair".into()),
        xend: Some("r".into()),
        yend: Some("pair".into()),
        ..Mapping::default()
    };
    stems.stat = stat.clone();
    stems.in_legend = false;
    let mut dots = Layer::new(
        "l1",
        "correlation",
        SeriesRole::ObservedStatistic,
        Geom::Point,
    );
    dots.table = Some("pairs".into());
    dots.mapping = Mapping {
        x: Some("r".into()),
        y: Some("pair".into()),
        fill: Some("r".into()),
        ..Mapping::default()
    };
    dots.stat = stat;
    dots.in_legend = false;
    let mut text = Layer::new("l2", "value", SeriesRole::Other, Geom::Text);
    text.table = Some("pairs".into());
    text.mapping = Mapping {
        x: Some("r".into()),
        y: Some("pair".into()),
        x_offset: Some("label_offset".into()),
        label: Some("value".into()),
        ..Mapping::default()
    };
    text.in_legend = false;
    figure.layers.extend([stems, dots, text]);
    figure.push_reference("zero", ReferenceLine::Vertical { x: 0.0 });
    figure.fill = Some(correlation_scale("correlation"));
    figure.notes.push(format!(
        "{} parameters, {total} pairs, each once (the matrix is symmetric, its diagonal one)",
        names.len()
    ));
    if hidden > 0 {
        figure.notes.push(format!(
            "{hidden} pairs with |r| < {minimum_abs} not listed"
        ));
    }
    if !undefined.is_empty() {
        figure
            .notes
            .push(format!("no correlation for: {}", undefined.join(", ")));
    }
    figure.notes.push(format!("method: {}", matrix.method));
    match qualification_of(&report.qualification) {
        Qualification::Unqualified { reason } => {
            figure.notes.push(format!("unqualified: {reason}"))
        }
        _ => figure.notes.push("qualified".into()),
    }
    figure.provenance.model_semantic_hash = Some(report.fitted_model_hash.clone());
    Some(figure)
}

/// The metric's eigenvalues, sorted, with the null cutoff, under its operator and chart.
pub fn spectrum(title_run: &str, report: &ParameterUncertaintyReport) -> Option<Figure> {
    let spectrum = &report.metric_spectrum;
    let eigenvalues: Vec<f64> = spectrum.directions.iter().map(|d| d.eigenvalue).collect();
    let largest = eigenvalues.iter().copied().fold(0.0, f64::max);
    let mut figure = information_spectrum(
        &[SpectrumRun {
            name: title_run.to_string(),
            operator: spectrum.operator.clone(),
            chart: report.provenance.chart.clone(),
            eigenvalues,
            signs: spectrum.directions.iter().map(|d| d.sign).collect(),
            numerical_rank: spectrum.numerical_rank,
            rank_tolerance: spectrum.rank_tolerance,
            outcome: outcome_word(&spectrum.outcome).to_string(),
        }],
        if largest > 0.0 {
            spectrum.rank_tolerance / largest
        } else {
            0.0
        },
    );
    builder::stamp(&mut figure, "metric_spectrum");
    figure.provenance.model_semantic_hash = Some(report.fitted_model_hash.clone());
    Some(figure)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn report() -> ParameterUncertaintyReport {
        let bytes = std::fs::read(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../validation/run-bundle/golden_bundle/parameter-uncertainty.json"
        ))
        .unwrap();
        serde_json::from_slice(&bytes).unwrap()
    }

    #[test]
    fn a_forest_draws_every_parameter_with_its_qualified_interval() {
        let r = report();
        let figure = forest(
            "estimates",
            &[NamedReport {
                name: "fit".into(),
                report: &r,
                source: None,
            }],
            &ModelForest {
                level: 0.95,
                scale: IntervalScale::Natural,
                relative_to: None,
                half_eye: false,
                layout: GroupLayout::Overlay,
            },
        )
        .unwrap();
        assert!(
            figure.problems(&[]).is_empty(),
            "{:?}",
            figure.problems(&[])
        );
        assert_eq!(figure.panels().len(), r.parameter_summaries.len());
        let interval = figure.layers[0].interval.as_ref().unwrap();
        assert_eq!(interval.qualification, Qualification::Qualified);
        assert_eq!(figure.layers[0].role, SeriesRole::Estimate);
        assert!(interval
            .description
            .starts_with("95% Wald interval on the natural scale"));
        // CL: 4.0267 ± 1.96 x 0.16789.
        let t = figure.table("s0_0").unwrap();
        let lower = t.column("lower").unwrap().values.number_at(0).unwrap();
        assert!(
            (lower - (4.02670685035209 - 1.959963984540054 * 0.16789413333101524)).abs() < 1e-9
        );
    }

    #[test]
    fn an_unqualified_report_makes_an_unqualified_interval_with_its_reasons() {
        let mut r = report();
        r.qualification.qualified = false;
        r.qualification.metric = MetricOutcome::RegularizedRankDeficient;
        let figure = forest(
            "estimates",
            &[NamedReport {
                name: "fit".into(),
                report: &r,
                source: None,
            }],
            &ModelForest {
                level: 0.9,
                scale: IntervalScale::Chart,
                relative_to: None,
                half_eye: false,
                layout: GroupLayout::Overlay,
            },
        )
        .unwrap();
        match &figure.layers[0].interval.as_ref().unwrap().qualification {
            Qualification::Unqualified { reason } => {
                assert!(reason.contains("rank deficient"), "{reason}")
            }
            other => panic!("{other:?}"),
        }
    }

    #[test]
    fn a_forest_relative_to_one_run_divides_every_row_by_its_estimate() {
        let r = report();
        let mut other = report();
        for s in other.parameter_summaries.iter_mut() {
            s.natural.estimate *= 1.5;
            s.natural.standard_deviation = s.natural.standard_deviation.map(|sd| sd * 1.5);
        }
        let runs = [
            NamedReport {
                name: "base".into(),
                report: &r,
                source: None,
            },
            NamedReport {
                name: "final".into(),
                report: &other,
                source: None,
            },
        ];
        let request = ModelForest {
            level: 0.95,
            scale: IntervalScale::Natural,
            relative_to: Some("base".into()),
            half_eye: true,
            layout: GroupLayout::Overlay,
        };
        let figure = forest("estimates", &runs, &request).unwrap();
        assert!(
            figure.problems(&[]).is_empty(),
            "{:?}",
            figure.problems(&[])
        );
        assert!(figure.panels().len() == 1 && figure.x.transform() == Transform::Log10);
        let finals = figure
            .layers
            .iter()
            .find(|l| l.name == "final" && l.role == SeriesRole::Estimate)
            .unwrap();
        let t = figure.table(finals.table.as_ref().unwrap()).unwrap();
        let estimates: Vec<f64> = (0..t.rows())
            .filter_map(|i| t.column("estimate").unwrap().values.number_at(i))
            .collect();
        assert!(
            estimates.iter().all(|e| (e - 1.5).abs() < 1e-12),
            "{estimates:?}"
        );
        assert!(finals
            .interval
            .as_ref()
            .unwrap()
            .description
            .contains("divided by base's estimate (its own uncertainty not included)"));
        let request = ModelForest {
            relative_to: Some("absent".into()),
            ..request
        };
        assert!(forest("estimates", &runs, &request)
            .unwrap_err()
            .contains("no run is named `absent`"));
    }

    #[test]
    fn the_correlation_and_spectrum_figures_are_valid() {
        let r = report();
        let c = correlation("correlation", &r, 0.0).unwrap();
        // 11 parameters: 55 pairs, each once; the highest first, the lowest (most negative) last.
        assert_eq!(c.table("pairs").unwrap().rows(), 55);
        assert!(
            matches!(&c.y, Scale::Discrete { levels, .. } if levels[0].contains("omega_covariance[ETA_V,ETA_CL]"))
        );
        let values = c
            .table("pairs")
            .unwrap()
            .column("r")
            .unwrap()
            .values
            .clone();
        let rs: Vec<f64> = (0..55).map(|i| values.number_at(i).unwrap()).collect();
        assert!(
            rs.windows(2).all(|w| w[0] >= w[1]),
            "ordered high to low: {rs:?}"
        );
        let cut = correlation("correlation", &r, 0.1).unwrap();
        assert!(
            cut.notes
                .iter()
                .any(|n| n.ends_with("pairs with |r| < 0.1 not listed")),
            "{:?}",
            cut.notes
        );
        assert!(c.problems(&[]).is_empty(), "{:?}", c.problems(&[]));
        assert!(c.notes.iter().any(|n| n == "qualified"));
        let s = spectrum("fit", &r).unwrap();
        assert!(s.problems(&[]).is_empty(), "{:?}", s.problems(&[]));
    }
}
