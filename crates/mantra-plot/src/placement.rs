//! The two pictures of a keyed comparison (issue #486), drawn alike for the NCA check's dose
//! profiles and a derived-metric check's subjects, from the numbers their summaries hold:
//!
//! * **Statistics**: the replicates' values of a population statistic as a histogram, their
//!   declared interval and median beneath it, the observed statistic a vertical segment, its
//!   place among the replicates in the notes.
//! * **Percentiles**: each observed unit's place among its own simulated values, as a density
//!   histogram on `[0, 1]` against the uniform density a calibrated model gives (a line at 1). The
//!   line is left out where units tie with their simulations: tied midranks are not uniform.

use crate::stat::{self, Bins, Closed, HistogramRequest, Normalization};
use crate::vpc_discrete::percent;
use crate::{
    Column, DataTable, EmptyPanels, Facet, FacetScales, FacetVariable, Figure, Geom,
    IntervalDefinition, Layer, Mapping, Qualification, ReferenceLine, SeriesRole, StatRecord,
};
use mantra_types::quantile::QuantileType;
use serde_json::json;
use std::collections::BTreeMap;

/// What every panel of a figure shares.
pub(crate) struct Study<'a> {
    /// The analysis a layer's record names (`nca_check`).
    pub analysis: &'a str,
    /// The panel column, and its label.
    pub column: &'a str,
    pub label: &'a str,
    /// Every panel's name, in order, drawn or not.
    pub names: &'a [String],
    /// What a value belongs to (`profiles`, `subjects`).
    pub units: &'a str,
    /// How a unit with a value is described (`estimable profiles`).
    pub with_value: &'a str,
    pub interval: f64,
    pub quantile_type: QuantileType,
    pub replicates: usize,
    pub request_digest: &'a str,
    pub qualification: Qualification,
}

/// One population statistic: the replicates' values and the observed one's place among them.
pub(crate) struct StatisticPanel {
    /// The statistic (`p50`, `mean`).
    pub label: String,
    pub values: Vec<f64>,
    /// Replicates whose statistic is defined, as the summary counts them.
    pub defined: usize,
    pub median: Option<f64>,
    pub lower: Option<f64>,
    pub upper: Option<f64>,
    pub observed: Option<f64>,
    pub undefined: Option<String>,
    pub percentile: Option<f64>,
}

/// Each unit's percentile among its own simulations.
pub(crate) struct PercentilePanel {
    pub values: Vec<f64>,
    /// Units with a simulated value equal to their observed one.
    pub tied: usize,
}

impl Study<'_> {
    pub(crate) fn facet(&self, scales: FacetScales) -> Facet {
        Facet::Wrap {
            variables: vec![FacetVariable {
                column: self.column.into(),
                label: self.label.into(),
                levels: self.names.to_vec(),
            }],
            columns: (self.names.len() as f64).sqrt().ceil() as u32,
            scales,
            empty: EmptyPanels::Show,
        }
    }

    fn panel_column(&self, panel: usize, rows: usize) -> Column {
        Column::category(
            self.column,
            self.names.to_vec(),
            vec![Some(panel as u32); rows],
        )
    }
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

fn bar_mapping() -> Mapping {
    Mapping {
        xmin: Some("xmin".into()),
        xmax: Some("xmax".into()),
        ymin: Some("ymin".into()),
        ymax: Some("ymax".into()),
        ..Mapping::default()
    }
}

/// Draws each panel's statistic, one a name of the study; the number drawn. A statistic no
/// replicate defines is a note.
pub(crate) fn draw_statistics(
    figure: &mut Figure,
    study: &Study,
    panels: &[StatisticPanel],
) -> Result<usize, String> {
    let request = HistogramRequest {
        bins: Bins::FreedmanDiaconis,
        closed: Closed::Left,
        normalization: Normalization::Count,
    };
    let interval_percent = percent(study.interval);
    let mut drawn = 0;
    for (panel, (name, p)) in study.names.iter().zip(panels).enumerate() {
        let label = &p.label;
        if p.values.is_empty() {
            figure.notes.push(format!(
                "{name}: the {label} is undefined in every replicate{}",
                p.undefined
                    .as_ref()
                    .map(|u| format!(" ({u})"))
                    .unwrap_or_default()
            ));
            continue;
        }
        drawn += 1;
        let defined = p.defined;
        let request = replicate_bins(&p.values, &request);
        let h = stat::histogram(&p.values, &request).map_err(|e| format!("{name}: {e}"))?;
        let top = h.counts.iter().copied().max().unwrap_or(1) as f64;
        let id = format!("hist{panel}");
        figure
            .tables
            .push(h.table(&id).with(study.panel_column(panel, h.counts.len())));
        let mut bars = Layer::new(
            format!("replicates{panel}"),
            "replicates' statistic",
            SeriesRole::SimulatedStatistic,
            Geom::Rect,
        );
        bars.table = Some(id);
        bars.mapping = bar_mapping();
        bars.stat = h.stat(&request);
        bars.opacity = Some(0.6);
        bars.in_legend = panel == 0;
        figure.layers.push(bars);
        // The interval and median of the replicates, under the bars.
        let interval_table = format!("interval{panel}");
        figure.tables.push(
            DataTable::new(&interval_table)
                .with(Column::number("median", vec![p.median]))
                .with(Column::number("lower", vec![p.lower]))
                .with(Column::number("upper", vec![p.upper]))
                .with(Column::finite("y", vec![-0.06 * top]))
                .with(study.panel_column(panel, 1)),
        );
        let mut interval = Layer::new(
            format!("interval{panel}"),
            format!("median and {interval_percent}% interval of the replicates"),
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
                "{interval_percent}% interval of the {label} over {defined} of {} replicates",
                study.replicates
            ),
            source: Some("simulation replicates".into()),
            level: Some(study.interval),
            scale: Some(study.analysis.into()),
            qualification: study.qualification.clone(),
        });
        interval.stat = StatRecord {
            transform: study.analysis.into(),
            algorithm: Some(format!(
                "each replicate's {label} over its {}, then their median and {interval_percent}% interval (Hyndman-Fan type {})",
                study.with_value,
                study.quantile_type.number()
            )),
            parameters: BTreeMap::from([
                ("replicates".to_string(), json!(study.replicates)),
                ("request_digest".to_string(), json!(study.request_digest)),
            ]),
            source_table: None,
        };
        interval.in_legend = panel == 0;
        figure.layers.push(interval);
        match p.observed {
            Some(v) => {
                let observed_table = format!("observed{panel}");
                figure.tables.push(
                    DataTable::new(&observed_table)
                        .with(Column::finite("x", vec![v]))
                        .with(Column::finite("y", vec![0.0]))
                        .with(Column::finite("yend", vec![1.08 * top]))
                        .with(study.panel_column(panel, 1)),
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
                if let Some(p) = p.percentile {
                    let place = if p >= 1.0 {
                        "above every one".to_string()
                    } else if p <= 0.0 {
                        "below every one".to_string()
                    } else {
                        format!("at the {} percentile", ordinal(p))
                    };
                    figure.notes.push(format!(
                        "{name}: observed {label} {place} of {defined} replicates"
                    ));
                }
            }
            None => figure.notes.push(format!(
                "{name}: observed {label} undefined ({})",
                p.undefined.clone().unwrap_or_default()
            )),
        }
        if defined < study.replicates {
            figure.notes.push(format!(
                "{name}: the {label} is defined in {defined} of {} replicates",
                study.replicates
            ));
        }
    }
    Ok(drawn)
}

/// Draws each panel's percentiles in `bins` equal bins; the number drawn.
pub(crate) fn draw_percentiles(
    figure: &mut Figure,
    study: &Study,
    panels: &[PercentilePanel],
    bins: usize,
) -> Result<usize, String> {
    let units = study.units;
    let request = HistogramRequest {
        bins: Bins::Edges {
            edges: (0..=bins).map(|i| i as f64 / bins as f64).collect(),
        },
        closed: Closed::Left,
        normalization: Normalization::Density,
    };
    let mut drawn = 0;
    for (panel, (name, p)) in study.names.iter().zip(panels).enumerate() {
        let values = &p.values;
        if values.is_empty() {
            figure.notes.push(format!(
                "{name}: no {} has an observed and simulated value",
                units.trim_end_matches('s')
            ));
            continue;
        }
        drawn += 1;
        let h = stat::histogram(values, &request).map_err(|e| format!("{name}: {e}"))?;
        let id = format!("hist{panel}");
        figure
            .tables
            .push(h.table(&id).with(study.panel_column(panel, h.counts.len())));
        let mut bars = Layer::new(
            format!("percentiles{panel}"),
            format!("observed {units}"),
            SeriesRole::ObservedStatistic,
            Geom::Rect,
        );
        bars.table = Some(id);
        bars.mapping = bar_mapping();
        bars.stat = h.stat(&request);
        bars.opacity = Some(0.6);
        bars.in_legend = panel == 0;
        figure.layers.push(bars);
        let lo = (1.0 - study.interval) / 2.0;
        let outside = values.iter().filter(|p| **p < lo || **p > 1.0 - lo).count();
        let expected = if p.tied == 0 {
            format!(
                " (expected about {:.1})",
                values.len() as f64 * (1.0 - study.interval)
            )
        } else {
            String::new()
        };
        figure.notes.push(format!(
            "{name}: {} {units}, {outside} with a percentile outside the central {}% of their simulations{expected}",
            values.len(),
            percent(study.interval),
        ));
        if p.tied > 0 {
            figure.notes.push(format!(
                "{name}: {} {units} tie with simulated values of their own; a tie counts half, and tied percentiles are not uniform even under the right model",
                p.tied
            ));
        }
    }
    if panels.iter().all(|p| p.tied == 0) {
        figure.push_reference("uniform", ReferenceLine::Horizontal { y: 1.0 });
    }
    Ok(drawn)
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
