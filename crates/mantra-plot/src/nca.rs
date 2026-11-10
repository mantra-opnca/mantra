//! NCA predictive check figures (issue #87, slice 3) from a `mantra.nca-check-summary/v1alpha1`:
//! nothing is recomputed, the summary's values are binned and drawn. One panel per metric (and
//! provider, where a metric is taken from two), each on its own scale.
//!
//! * **Statistics**: the replicates' values of one population statistic (the median of AUClast
//!   across profiles, say) as a histogram, their declared interval and median as an interval
//!   beneath it, and the observed statistic as a vertical segment, its place among the
//!   replicates in the notes.
//! * **Percentiles**: each observed profile's place among its own simulated values, as a density
//!   histogram on `[0, 1]` against the uniform density a calibrated model gives (a line at 1).

use crate::stat::{self, Bins, Closed, HistogramRequest, Normalization};
use crate::{
    builder, Column, DataTable, EmptyPanels, Facet, FacetScales, FacetVariable, Figure, Geom,
    IntervalDefinition, Layer, Mapping, Qualification, ReferenceLine, Scale, SeriesRole,
    StatRecord,
};
use mantra_predictive_check::nca::{MetricCheck, NcaCheckSummary, NcaMetric, Statistic};
use serde_json::json;
use std::collections::BTreeMap;

/// The metric as it is written on a figure.
pub fn metric_label(metric: NcaMetric) -> &'static str {
    match metric {
        NcaMetric::Cmax => "Cmax",
        NcaMetric::Tmax => "Tmax",
        NcaMetric::Cmin => "Cmin",
        NcaMetric::Tmin => "Tmin",
        NcaMetric::Clast => "Clast",
        NcaMetric::Tlast => "Tlast",
        NcaMetric::Auclast => "AUClast",
        NcaMetric::LambdaZ => "λz",
        NcaMetric::HalfLife => "t½",
        NcaMetric::AucinfObs => "AUCinf,obs",
        NcaMetric::AucinfPred => "AUCinf,pred",
        NcaMetric::PctAucExtrapolated => "AUC extrapolated (%)",
        NcaMetric::Cl => "CL",
        NcaMetric::ClF => "CL/F",
        NcaMetric::Vz => "Vz",
        NcaMetric::VzF => "Vz/F",
        NcaMetric::MrtInf => "MRTinf",
        NcaMetric::Auctau => "AUCtau",
        NcaMetric::Cavgss => "Cavg,ss",
        NcaMetric::FluctuationPct => "Fluctuation (%)",
        NcaMetric::SwingPct => "Swing (%)",
    }
}

/// Each metric's panel name: its label, with the provider where the metric has two.
fn panel_names(summary: &NcaCheckSummary) -> Vec<String> {
    summary
        .metrics
        .iter()
        .map(|m| {
            let twice = summary
                .metrics
                .iter()
                .filter(|o| o.metric == m.metric)
                .count()
                > 1;
            if twice {
                format!(
                    "{} · {}",
                    metric_label(m.metric),
                    serde_json::to_value(m.provider)
                        .ok()
                        .and_then(|v| v.as_str().map(str::to_string))
                        .unwrap_or_default()
                )
            } else {
                metric_label(m.metric).to_string()
            }
        })
        .collect()
}

fn facet(names: &[String], scales: FacetScales) -> Facet {
    Facet::Wrap {
        variables: vec![FacetVariable {
            column: "metric".into(),
            label: "metric".into(),
            levels: names.to_vec(),
        }],
        columns: (names.len() as f64).sqrt().ceil() as u32,
        scales,
        empty: EmptyPanels::Show,
    }
}

fn panel_column(names: &[String], panel: usize, rows: usize) -> Column {
    Column::category("metric", names.to_vec(), vec![Some(panel as u32); rows])
}

/// `0.6` as `60th`.
fn ordinal(p: f64) -> String {
    // Strictly inside (0, 1) stays inside 1st..99th: "100th" would read as above every one.
    let n = ((p * 100.0).round() as u32).clamp(1, 99);
    let suffix = match (n % 10, n % 100) {
        (_, 11..=13) => "th",
        (1, _) => "st",
        (2, _) => "nd",
        (3, _) => "rd",
        _ => "th",
    };
    format!("{n}{suffix}")
}

fn percent(p: f64) -> String {
    let s = format!("{:.1}", p * 100.0);
    s.trim_end_matches(".0").to_string()
}

fn base(summary: &NcaCheckSummary, title: String, x: &str, y: &str) -> Figure {
    let mut figure = Figure::new(title, Scale::continuous(x), Scale::continuous(y));
    builder::stamp(&mut figure, "nca_check");
    figure.analysis = Some("nca_check".into());
    figure.provenance.model_semantic_hash = summary.sources.get("model_hash").cloned();
    figure.provenance.events_fingerprint = summary.sources.get("events_fingerprint").cloned();
    figure.provenance.endpoint = Some(summary.endpoint.clone());
    figure.provenance.request_digest = Some(summary.request_digest.clone());
    figure.provenance.objective = Some(format!(
        "{} replicates, seed {}",
        summary.replicates,
        summary
            .sources
            .get("simulation_seed")
            .cloned()
            .unwrap_or_default()
    ));
    figure
}

/// Notes every NCA figure carries: the denominators of each metric and the summary's own notes.
fn denominator_notes(summary: &NcaCheckSummary, names: &[String], figure: &mut Figure) {
    let profiles = summary.profiles.len();
    for (m, name) in summary.metrics.iter().zip(names) {
        if m.observed_estimable < profiles {
            figure.notes.push(format!(
                "{name}: {} of {profiles} observed profiles estimable ({})",
                m.observed_estimable,
                reasons(&m.observed_not_estimable)
            ));
        }
        if !m.simulated_not_estimable.is_empty() {
            figure.notes.push(format!(
                "{name}: {} to {} of {profiles} simulated profiles estimable per replicate ({})",
                m.simulated_estimable_range[0],
                m.simulated_estimable_range[1],
                reasons(&m.simulated_not_estimable)
            ));
        }
    }
    figure.notes.push(format!(
        "design assumptions: {}",
        summary.request.design_assumptions
    ));
    figure.notes.extend(summary.notes.iter().cloned());
}

fn reasons(map: &BTreeMap<String, usize>) -> String {
    map.iter()
        .map(|(k, v)| format!("{v} {k}"))
        .collect::<Vec<_>>()
        .join(", ")
}

fn qualification(summary: &NcaCheckSummary) -> Qualification {
    if summary.absent_simulated_profiles == 0 {
        Qualification::Qualified
    } else {
        Qualification::Unqualified {
            reason: format!(
                "{} simulated profiles absent (failed subject simulations), kept in the denominator",
                summary.absent_simulated_profiles
            ),
        }
    }
}

/// The index of the statistic named `label` (`p50`, `mean`, `geometric mean`), or the median
/// where none is named and the request has one, else the first.
pub fn statistic_index(summary: &NcaCheckSummary, label: Option<&str>) -> Result<usize, String> {
    let labels: Vec<String> = summary
        .request
        .statistics
        .iter()
        .map(Statistic::label)
        .collect();
    match label {
        Some(l) => labels.iter().position(|s| s == l).ok_or_else(|| {
            format!(
                "the check has no statistic `{l}` (it has {})",
                labels.join(", ")
            )
        }),
        None => Ok(summary
            .request
            .statistics
            .iter()
            .position(|s| matches!(s, Statistic::Quantile { probability } if *probability == 0.5))
            .unwrap_or(0)),
    }
}

fn statistic_title(statistic: &Statistic) -> String {
    match statistic {
        Statistic::Quantile { probability } if *probability == 0.5 => "Median".into(),
        Statistic::Quantile { probability } => format!("{}th percentile", percent(*probability)),
        Statistic::Mean => "Mean".into(),
        Statistic::GeometricMean => "Geometric mean".into(),
    }
}

/// The replicates' values of statistic `index` against the observed one, a panel per metric.
pub fn statistics_figure(summary: &NcaCheckSummary, index: usize) -> Result<Figure, String> {
    let statistic = summary
        .request
        .statistics
        .get(index)
        .ok_or_else(|| format!("the check has no statistic {index}"))?;
    let names = panel_names(summary);
    let mut figure = base(
        summary,
        format!(
            "NCA check · {} across profiles · {}",
            statistic_title(statistic),
            summary.endpoint
        ),
        "Statistic",
        "Replicates",
    );
    let request = HistogramRequest {
        bins: Bins::FreedmanDiaconis,
        closed: Closed::Left,
        normalization: Normalization::Count,
    };
    let qualification = qualification(summary);
    let mut kept = Vec::new();
    for (panel, m) in summary.metrics.iter().enumerate() {
        let sim = &m.simulated[index];
        let obs = &m.observed[index];
        let values: Vec<f64> = sim.replicate_values.iter().flatten().copied().collect();
        let name = &names[panel];
        if values.is_empty() {
            figure.notes.push(format!(
                "{name}: the {} is undefined in every replicate{}",
                statistic.label(),
                obs.undefined
                    .as_ref()
                    .map(|u| format!(" ({u})"))
                    .unwrap_or_default()
            ));
            continue;
        }
        kept.push(panel);
        let request = replicate_bins(&values, &request);
        let h = stat::histogram(&values, &request).map_err(|e| format!("{name}: {e}"))?;
        let top = h.counts.iter().copied().max().unwrap_or(1) as f64;
        let id = format!("hist{panel}");
        figure.tables.push(
            h.table(&id)
                .with(panel_column(&names, panel, h.counts.len())),
        );
        let mut bars = Layer::new(
            format!("replicates{panel}"),
            "replicates' statistic",
            SeriesRole::SimulatedStatistic,
            Geom::Rect,
        );
        bars.table = Some(id);
        bars.mapping = Mapping {
            xmin: Some("xmin".into()),
            xmax: Some("xmax".into()),
            ymin: Some("ymin".into()),
            ymax: Some("ymax".into()),
            ..Mapping::default()
        };
        bars.stat = h.stat(&request);
        bars.opacity = Some(0.6);
        bars.in_legend = panel == 0;
        figure.layers.push(bars);
        // The interval and median of the replicates, under the bars.
        let interval_table = format!("interval{panel}");
        figure.tables.push(
            DataTable::new(&interval_table)
                .with(Column::number("median", vec![sim.median]))
                .with(Column::number("lower", vec![sim.lower]))
                .with(Column::number("upper", vec![sim.upper]))
                .with(Column::finite("y", vec![-0.06 * top]))
                .with(panel_column(&names, panel, 1)),
        );
        let mut interval = Layer::new(
            format!("interval{panel}"),
            format!(
                "median and {}% interval of the replicates",
                percent(summary.request.interval)
            ),
            SeriesRole::SimulatedStatistic,
            Geom::Point,
        );
        interval.table = Some(interval_table);
        interval.mapping = Mapping {
            x: Some("median".into()),
            y: Some("y".into()),
            xmin: Some("lower".into()),
            xmax: Some("upper".into()),
            ..Mapping::default()
        };
        interval.interval = Some(IntervalDefinition {
            description: format!(
                "{}% interval of the {} over {} of {} replicates",
                percent(summary.request.interval),
                statistic.label(),
                sim.defined_replicates,
                summary.replicates
            ),
            source: Some("simulation replicates".into()),
            level: Some(summary.request.interval),
            scale: Some("nca_check".into()),
            qualification: qualification.clone(),
        });
        interval.stat = StatRecord {
            transform: "nca_check".into(),
            algorithm: Some(format!(
                "each replicate's {} over its estimable profiles, then their median and {}% interval (Hyndman-Fan type {})",
                statistic.label(),
                percent(summary.request.interval),
                summary.request.quantile_type.number()
            )),
            parameters: BTreeMap::from([
                ("replicates".to_string(), json!(summary.replicates)),
                ("request_digest".to_string(), json!(summary.request_digest)),
            ]),
            source_table: None,
        };
        interval.in_legend = panel == 0;
        figure.layers.push(interval);
        match obs.value {
            Some(v) => {
                let observed_table = format!("observed{panel}");
                figure.tables.push(
                    DataTable::new(&observed_table)
                        .with(Column::finite("x", vec![v]))
                        .with(Column::finite("y", vec![0.0]))
                        .with(Column::finite("yend", vec![1.08 * top]))
                        .with(panel_column(&names, panel, 1)),
                );
                let mut observed = Layer::new(
                    format!("observed{panel}"),
                    "observed statistic",
                    SeriesRole::ObservedStatistic,
                    Geom::Segment,
                );
                observed.table = Some(observed_table);
                observed.mapping = Mapping {
                    x: Some("x".into()),
                    y: Some("y".into()),
                    xend: Some("x".into()),
                    yend: Some("yend".into()),
                    ..Mapping::default()
                };
                observed.in_legend = panel == 0;
                figure.layers.push(observed);
                if let Some(p) = sim.observed_percentile {
                    let place = if p >= 1.0 {
                        "above every one".to_string()
                    } else if p <= 0.0 {
                        "below every one".to_string()
                    } else {
                        format!("at the {} percentile", ordinal(p))
                    };
                    figure.notes.push(format!(
                        "{name}: observed {} {place} of {} replicates",
                        statistic.label(),
                        sim.defined_replicates
                    ));
                }
            }
            None => figure.notes.push(format!(
                "{name}: observed {} undefined ({})",
                statistic.label(),
                obs.undefined.clone().unwrap_or_default()
            )),
        }
        if sim.defined_replicates < summary.replicates {
            figure.notes.push(format!(
                "{name}: the {} is defined in {} of {} replicates",
                statistic.label(),
                sim.defined_replicates,
                summary.replicates
            ));
        }
    }
    if kept.is_empty() {
        return Err(format!(
            "the {} is undefined for every metric in every replicate: there is nothing to draw",
            statistic.label()
        ));
    }
    figure.facet = Some(facet(&names, FacetScales::Free));
    denominator_notes(summary, &names, &mut figure);
    Ok(figure)
}

/// Most bins a replicates' histogram takes; a statistic with at most this many distinct values
/// takes a bin per value instead.
const MAXIMUM_BINS: usize = 40;
const DISTINCT_BARS: usize = 15;

/// The bins of a replicates' histogram: one per value where the statistic takes few (a Tmax on
/// the sampling times), centred on it; else Freedman–Diaconis, at most [`MAXIMUM_BINS`].
fn replicate_bins(values: &[f64], request: &HistogramRequest) -> HistogramRequest {
    let mut distinct: Vec<f64> = values.to_vec();
    distinct.sort_by(|a, b| a.partial_cmp(b).expect("finite"));
    distinct.dedup();
    if distinct.len() <= DISTINCT_BARS {
        let gap = distinct
            .windows(2)
            .map(|w| w[1] - w[0])
            .fold(f64::INFINITY, f64::min);
        let range = distinct[distinct.len() - 1] - distinct[0];
        // Bars at least a thirtieth of the range wide, narrowed only where two values are closer.
        let half = if gap.is_finite() {
            (gap / 2.0).max(range / (2.0 * DISTINCT_BARS as f64))
        } else {
            (distinct[0].abs() * 0.05).max(0.5)
        };
        let mut edges = vec![distinct[0] - half];
        for w in distinct.windows(2) {
            let mid = (w[0] + w[1]) / 2.0;
            // A shared edge where two values are close, a gap where they are not.
            if w[1] - w[0] > 2.0 * half {
                edges.push(w[0] + half);
                edges.push(w[1] - half);
            } else {
                edges.push(mid);
            }
        }
        edges.push(distinct[distinct.len() - 1] + half);
        return HistogramRequest {
            bins: Bins::Edges { edges },
            ..request.clone()
        };
    }
    match stat::histogram(values, request) {
        Ok(h) if h.counts.len() > MAXIMUM_BINS => HistogramRequest {
            bins: Bins::Count {
                count: MAXIMUM_BINS,
            },
            ..request.clone()
        },
        _ => request.clone(),
    }
}

/// Each observed profile's percentile among its simulated values, a density histogram per metric
/// against the uniform.
pub fn percentiles_figure(summary: &NcaCheckSummary, bins: usize) -> Result<Figure, String> {
    let names = panel_names(summary);
    let mut figure = base(
        summary,
        format!(
            "NCA check · each profile against its simulations · {}",
            summary.endpoint
        ),
        "Percentile of the observed profile among its simulations",
        "Density",
    );
    let request = HistogramRequest {
        bins: Bins::Edges {
            edges: (0..=bins).map(|i| i as f64 / bins as f64).collect(),
        },
        closed: Closed::Left,
        normalization: Normalization::Density,
    };
    let mut drawn = 0;
    for (panel, m) in summary.metrics.iter().enumerate() {
        let values = profile_percentiles(m);
        let name = &names[panel];
        if values.is_empty() {
            figure.notes.push(format!(
                "{name}: no profile has an observed and simulated value"
            ));
            continue;
        }
        drawn += 1;
        let h = stat::histogram(&values, &request).map_err(|e| format!("{name}: {e}"))?;
        let id = format!("hist{panel}");
        figure.tables.push(
            h.table(&id)
                .with(panel_column(&names, panel, h.counts.len())),
        );
        let mut bars = Layer::new(
            format!("percentiles{panel}"),
            "observed profiles",
            SeriesRole::ObservedStatistic,
            Geom::Rect,
        );
        bars.table = Some(id);
        bars.mapping = Mapping {
            xmin: Some("xmin".into()),
            xmax: Some("xmax".into()),
            ymin: Some("ymin".into()),
            ymax: Some("ymax".into()),
            ..Mapping::default()
        };
        bars.stat = h.stat(&request);
        bars.opacity = Some(0.6);
        bars.in_legend = panel == 0;
        figure.layers.push(bars);
        let outside = values
            .iter()
            .filter(|p| {
                let lo = (1.0 - summary.request.interval) / 2.0;
                **p < lo || **p > 1.0 - lo
            })
            .count();
        figure.notes.push(format!(
            "{name}: {} profiles, {outside} with a percentile outside the central {}% of their simulations (expected about {:.1})",
            values.len(),
            percent(summary.request.interval),
            values.len() as f64 * (1.0 - summary.request.interval)
        ));
    }
    if drawn == 0 {
        return Err("no metric has a profile with an observed and simulated value".into());
    }
    figure.push_reference("uniform", ReferenceLine::Horizontal { y: 1.0 });
    figure.facet = Some(facet(&names, FacetScales::FreeY));
    denominator_notes(summary, &names, &mut figure);
    Ok(figure)
}

fn profile_percentiles(m: &MetricCheck) -> Vec<f64> {
    m.profiles.iter().filter_map(|p| p.percentile).collect()
}
