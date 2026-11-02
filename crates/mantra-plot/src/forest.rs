//! The forest (issue #87): estimates with their intervals, one row per item (a parameter, a
//! covariate level, a scenario), several series (models, metrics) side by side in a row in their
//! own colours or each in a panel of its own, a reference line, a declared band (an equivalence
//! range) and, where asked, a half-eye: the distribution behind each estimate drawn above it.
//! A half-eye is a density of the draws a source holds (parameter draws, simulated realisations),
//! or, where it holds none, the normal its interval implies, labelled as such and never as a
//! sampled distribution. Every interval keeps its definition and qualification on its layer.

use crate::distribution::{layer, texts};
use crate::stat::{self, DensityRequest, StatError};
use crate::{
    builder, Column, ColumnRole, DataTable, EmptyPanels, Facet, FacetScales, FacetVariable, Figure,
    Geom, IntervalDefinition, Mapping, ReferenceLine, Scale, SeriesRole, StatRecord, Transform,
};
use serde_json::json;

/// The distribution behind one estimate, for its half-eye.
#[derive(Debug, Clone, PartialEq)]
pub enum RowDensity {
    /// Draws of the quantity, with what they are (`500 parameter draws from the covariance`).
    Draws {
        values: Vec<f64>,
        description: String,
    },
    /// The normal an interval implies (a Wald interval's), drawn as that and named so.
    ImpliedNormal { mean: f64, standard_deviation: f64 },
}

/// One estimate of one item by one series.
#[derive(Debug, Clone, PartialEq)]
pub struct ForestRow {
    pub item: String,
    pub series: String,
    /// A panel of its own (a metric, a parameter group), where the rows are split.
    pub panel: Option<String>,
    pub estimate: f64,
    pub interval: Option<(f64, f64)>,
    pub definition: IntervalDefinition,
    pub density: Option<RowDensity>,
}

/// How the series of a row are told apart.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ForestLayout {
    /// Side by side in each row, each in its own colour and marker.
    Overlay,
    /// One panel per series.
    Panels,
}

/// Whether the items share a value axis.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ItemAxes {
    /// One value axis: items are rows (ratios, effects on one scale).
    Shared,
    /// A panel per item with its own value axis, the series its rows (raw estimates of parameters
    /// on different scales).
    PerItem,
}

/// A declared range of the value shaded across the panel.
#[derive(Debug, Clone, PartialEq)]
pub struct Band {
    pub from: f64,
    pub to: f64,
    pub label: String,
}

#[derive(Debug, Clone, PartialEq)]
pub struct ForestRequest {
    pub value: Scale,
    pub items: ItemAxes,
    pub layout: ForestLayout,
    pub reference: Option<f64>,
    pub band: Option<Band>,
    pub half_eye: bool,
    pub density: DensityRequest,
}

impl ForestRequest {
    pub fn new(value: Scale) -> Self {
        Self {
            value,
            items: ItemAxes::Shared,
            layout: ForestLayout::Overlay,
            reference: None,
            band: None,
            half_eye: false,
            density: DensityRequest {
                cut: 1.0,
                points: 128,
                ..DensityRequest::default()
            },
        }
    }
}

fn first_appearance(values: impl Iterator<Item = String>) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    for v in values {
        if !out.contains(&v) {
            out.push(v);
        }
    }
    out
}

/// A half-eye's outline, (value, height) along the curve with heights scaled to a peak of one,
/// and the density's record where it is one.
type Curve = (Vec<(f64, f64)>, Option<StatRecord>);

/// A half-eye's outline: (value, height) along the curve, heights scaled to a peak of one.
fn curve(density: &RowDensity, log: bool, request: &DensityRequest) -> Result<Curve, String> {
    match density {
        RowDensity::Draws { values, .. } => {
            let (on_scale, off): (Vec<f64>, usize) = if log {
                let positive: Vec<f64> = values
                    .iter()
                    .filter(|v| v.is_finite() && **v > 0.0)
                    .map(|v| mantra_types::math::log10(*v))
                    .collect();
                let off = values.len() - positive.len();
                (positive, off)
            } else {
                (values.clone(), 0)
            };
            // A distribution with part of its mass at or below zero has no half-eye on a log
            // axis: drawn, it would be a slab cut at the panel's edge.
            if off > 0 {
                return Err(format!(
                    "{off} of {} draws are at or below zero, off the log scale",
                    values.len()
                ));
            }
            let d = stat::density(&on_scale, request).map_err(|e| e.to_string())?;
            let peak = d.y.iter().copied().fold(0.0, f64::max);
            let back = |g: f64| {
                if log {
                    mantra_types::math::powf(10.0, g)
                } else {
                    g
                }
            };
            let points =
                d.x.iter()
                    .zip(&d.y)
                    .map(|(g, y)| (back(*g), y / peak))
                    .collect();
            Ok((points, Some(d.stat(request))))
        }
        RowDensity::ImpliedNormal {
            mean,
            standard_deviation: sd,
        } => {
            if !(sd.is_finite() && *sd > 0.0) {
                return Err(format!(
                    "the implied normal's standard deviation {sd} is not positive"
                ));
            }
            if log && mean - 4.0 * sd <= 0.0 {
                return Err("implied normal reaches zero, off the log scale".into());
            }
            let points = (0..=128)
                .map(|i| {
                    let z = -4.0 + 8.0 * i as f64 / 128.0;
                    (mean + z * sd, mantra_types::math::exp(-0.5 * z * z))
                })
                .collect();
            Ok((points, None))
        }
    }
}

/// The forest of `rows` under `request` (see the module documentation).
pub fn forest(
    title: &str,
    rows: &[ForestRow],
    request: &ForestRequest,
) -> Result<Figure, StatError> {
    if rows.is_empty() {
        return Err(StatError("a forest needs at least one estimate".into()));
    }
    let panelled = rows.iter().any(|r| r.panel.is_some());
    if panelled && (request.items == ItemAxes::PerItem || request.layout == ForestLayout::Panels) {
        return Err(StatError(
            "rows split into panels of their own take neither a panel per item nor a panel per series".into(),
        ));
    }
    if request.items == ItemAxes::PerItem && request.layout == ForestLayout::Panels {
        return Err(StatError(
            "a panel per item puts the series on the rows: it takes no panel per series".into(),
        ));
    }
    let items = first_appearance(rows.iter().map(|r| r.item.clone()));
    let series = first_appearance(rows.iter().map(|r| r.series.clone()));
    let panels = first_appearance(rows.iter().filter_map(|r| r.panel.clone()));
    let log = request.value.transform() == Transform::Log10;
    let per_item = request.items == ItemAxes::PerItem;
    // The rows of the y axis, the facet and its column.
    let (rows_axis, facet): (Vec<String>, Option<(&str, Vec<String>)>) = if per_item {
        (series.clone(), Some(("item", items.clone())))
    } else if request.layout == ForestLayout::Panels && series.len() > 1 {
        (items.clone(), Some(("series", series.clone())))
    } else if panelled {
        (items.clone(), Some(("panel", panels.clone())))
    } else {
        (items.clone(), None)
    };
    let dodged = !per_item && request.layout == ForestLayout::Overlay && series.len() > 1;
    let step = if dodged {
        0.8 / series.len() as f64
    } else {
        0.0
    };
    let height = if dodged { 0.9 * step } else { 0.7 };
    let mut figure = Figure::new(
        title,
        request.value.clone(),
        Scale::Discrete {
            label: String::new(),
            levels: rows_axis.clone(),
        },
    );
    builder::stamp(&mut figure, "forest");
    let mut density_layers = Vec::new();
    let mut estimate_layers = Vec::new();
    // Half-eyes not drawn, by reason: (reason, rows).
    let mut skipped: Vec<(String, Vec<String>)> = Vec::new();
    let mut skip =
        |reason: String, row: String| match skipped.iter_mut().find(|(r, _)| *r == reason) {
            Some((_, rows)) => rows.push(row),
            None => skipped.push((reason, vec![row])),
        };
    let mut implied = 0usize;
    let mut draw_descriptions: Vec<String> = Vec::new();
    for (k, name) in series.iter().enumerate() {
        let dodge = if dodged {
            ((series.len() - 1) as f64 / 2.0 - k as f64) * step
        } else {
            0.0
        };
        let mine: Vec<&ForestRow> = rows.iter().filter(|r| &r.series == name).collect();
        let missing: Vec<&str> = items
            .iter()
            .filter(|i| !mine.iter().any(|r| &r.item == *i))
            .map(String::as_str)
            .collect();
        if !missing.is_empty() && !per_item {
            figure
                .notes
                .push(format!("not estimated by {name}: {}", missing.join(", ")));
        }
        // One layer per interval definition, so every interval carries its own.
        let definitions = first_appearance(
            mine.iter()
                .map(|r| serde_json::to_string(&r.definition).unwrap_or_default()),
        );
        for (d, key) in definitions.iter().enumerate() {
            let these: Vec<&&ForestRow> = mine
                .iter()
                .filter(|r| serde_json::to_string(&r.definition).unwrap_or_default() == *key)
                .collect();
            let table = format!("s{k}_{d}");
            let y_of = |r: &ForestRow| {
                if per_item {
                    r.series.clone()
                } else {
                    r.item.clone()
                }
            };
            let facet_of = |r: &ForestRow| -> Option<String> {
                match facet.as_ref().map(|(c, _)| *c) {
                    Some("item") => Some(r.item.clone()),
                    Some("series") => Some(r.series.clone()),
                    Some(_) => r.panel.clone(),
                    None => None,
                }
            };
            let mut t = DataTable::new(&table)
                .with(Column::text(
                    "row",
                    ColumnRole::Value,
                    texts(these.iter().map(|r| y_of(r))),
                ))
                .with(Column::finite("estimate", these.iter().map(|r| r.estimate)))
                .with(Column::number(
                    "lower",
                    these
                        .iter()
                        .map(|r| r.interval.map(|i| i.0).filter(|v| v.is_finite()))
                        .collect(),
                ))
                .with(Column::number(
                    "upper",
                    these
                        .iter()
                        .map(|r| r.interval.map(|i| i.1).filter(|v| v.is_finite()))
                        .collect(),
                ))
                .with(Column::finite("dodge", these.iter().map(|_| dodge)));
            if let Some((column, levels)) = &facet {
                let codes = these
                    .iter()
                    .map(|r| {
                        facet_of(r)
                            .and_then(|v| levels.iter().position(|l| *l == v))
                            .map(|i| i as u32)
                    })
                    .collect();
                t = t.with(Column::category(*column, levels.clone(), codes));
            }
            figure.tables.push(t);
            let id = format!("e{k}_{d}");
            let mut l = layer(
                &id,
                name,
                SeriesRole::Estimate,
                Geom::Point,
                &table,
                Mapping {
                    x: Some("estimate".into()),
                    y: Some("row".into()),
                    xmin: Some("lower".into()),
                    xmax: Some("upper".into()),
                    y_offset: Some("dodge".into()),
                    ..Mapping::default()
                },
            );
            l.interval = Some(these[0].definition.clone());
            estimate_layers.push(l);
            if !request.half_eye {
                continue;
            }
            // The half-eyes of these rows, above each row's mark, in the series' colour.
            let (mut vx, mut vy, mut vh, mut group, mut facet_codes) =
                (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new());
            let mut stat_record = None;
            for r in &these {
                let Some(density) = &r.density else {
                    skip(
                        "no draws or interval".into(),
                        format!("{} {}", r.series, r.item),
                    );
                    continue;
                };
                match curve(density, log, &request.density) {
                    Ok((points, record)) => {
                        match density {
                            RowDensity::Draws { description, .. } => {
                                if !draw_descriptions.contains(description) {
                                    draw_descriptions.push(description.clone());
                                }
                            }
                            RowDensity::ImpliedNormal { .. } => implied += 1,
                        }
                        if stat_record.is_none() {
                            stat_record = record;
                        }
                        let code = facet.as_ref().and_then(|(_, levels)| {
                            facet_of(r)
                                .and_then(|v| levels.iter().position(|l| *l == v))
                                .map(|i| i as u32)
                        });
                        let key = format!("{} | {}", r.series, r.item);
                        let ends = [(points[points.len() - 1].0, 0.0), (points[0].0, 0.0)];
                        for (x, h) in points.iter().chain(ends.iter()) {
                            vx.push(*x);
                            vy.push(y_of(r));
                            vh.push(dodge + height * h);
                            group.push(key.clone());
                            facet_codes.push(code);
                        }
                    }
                    Err(e) => skip(e, format!("{} {}", r.series, r.item)),
                }
            }
            if vx.is_empty() {
                continue;
            }
            let dtable = format!("{table}_density");
            let mut t = DataTable::new(&dtable)
                .with(Column::finite("value", vx))
                .with(Column::text("row", ColumnRole::Value, texts(vy)))
                .with(Column::finite("height", vh))
                .with(Column::text("half_eye", ColumnRole::Value, texts(group)));
            if let Some((column, levels)) = &facet {
                t = t.with(Column::category(*column, levels.clone(), facet_codes));
            }
            figure.tables.push(t);
            let mut h = layer(
                &format!("h{k}_{d}"),
                name,
                SeriesRole::Distribution,
                Geom::Polygon,
                &dtable,
                Mapping {
                    x: Some("value".into()),
                    y: Some("row".into()),
                    y_offset: Some("height".into()),
                    group: Some("half_eye".into()),
                    ..Mapping::default()
                },
            );
            h.attached_to = Some(id.clone());
            h.in_legend = false;
            h.opacity = Some(0.35);
            let mut record = stat_record.unwrap_or_else(|| StatRecord {
                transform: "implied_normal".into(),
                algorithm: None,
                parameters: Default::default(),
                source_table: None,
            });
            record.transform = "half_eye".into();
            record.algorithm = Some(
                "each estimate's distribution above its row, scaled to its own peak: a kernel density of its draws, or the normal its interval implies".into(),
            );
            record
                .parameters
                .insert("height_in_rows".into(), json!(height));
            record.parameters.remove("bandwidth");
            h.stat = record;
            density_layers.push(h);
        }
    }
    // Drawn bottom to top: the band, the half-eyes, the reference line, the estimates.
    if let Some(band) = &request.band {
        figure.push_reference(
            &band.label,
            ReferenceLine::VerticalBand {
                from: band.from,
                to: band.to,
            },
        );
    }
    figure.layers.extend(density_layers);
    if let Some(x) = request.reference {
        figure.push_reference("reference", ReferenceLine::Vertical { x });
    }
    figure.layers.extend(estimate_layers);
    if let Some((column, levels)) = facet {
        figure.facet = Some(Facet::Wrap {
            variables: vec![FacetVariable {
                column: column.into(),
                label: column.into(),
                levels,
            }],
            columns: if per_item { 4 } else { 2 },
            scales: if per_item {
                FacetScales::FreeX
            } else {
                FacetScales::Fixed
            },
            empty: EmptyPanels::Show,
        });
    }
    if request.half_eye {
        if !draw_descriptions.is_empty() {
            figure.notes.push(format!(
                "half-eyes: densities of {}",
                draw_descriptions.join("; ")
            ));
        }
        if implied > 0 {
            figure.notes.push(format!(
                "{implied} half-eyes are the normal their interval implies, not a sampled distribution"
            ));
        }
        for (reason, rows) in &skipped {
            figure.notes.push(format!(
                "half-eyes not drawn ({reason}): {}",
                rows.join(", ")
            ));
        }
    }
    if let Some(band) = &request.band {
        figure.notes.push(format!(
            "shaded: {} ({} to {})",
            band.label, band.from, band.to
        ));
    }
    Ok(figure)
}

/// How an exposure ratio is formed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Pairing {
    /// Each realisation of a scenario over the median of the reference's.
    ReferenceMedian,
    /// Each realisation over the reference's realisation of the same subject and draws: defined
    /// only where both reports hold the same realisations from the same seed.
    ByRealisation,
}

/// One scenario's derived metrics (`mantra metrics`), labelled: a covariate level, a dosing arm,
/// an interaction.
pub struct MetricSource<'a> {
    pub label: String,
    pub report: &'a mantra_engine::derived_metrics::DerivedMetricReport,
}

type RealisationKey = (String, Option<usize>, Option<usize>, Option<usize>);

/// Each realisation's value of `metric`, and what the realisations without one were.
fn metric_values(
    report: &mantra_engine::derived_metrics::DerivedMetricReport,
    metric: &str,
) -> (
    Vec<(RealisationKey, f64)>,
    std::collections::BTreeMap<String, usize>,
) {
    let mut values = Vec::new();
    let mut without: std::collections::BTreeMap<String, usize> = Default::default();
    for r in &report.results {
        let key = (
            r.subject.0.clone(),
            r.parameter_draw,
            r.variability_draw,
            r.noise_draw,
        );
        match r.metrics.iter().find(|m| m.id == metric) {
            Some(m) => match m.value.filter(|v| v.is_finite()) {
                Some(v) if m.status == mantra_engine::derived_metrics::MetricStatus::Ok => {
                    values.push((key, v))
                }
                _ => {
                    let status = serde_json::to_value(m.status)
                        .ok()
                        .and_then(|v| v.as_str().map(str::to_string));
                    *without
                        .entry(status.unwrap_or_else(|| "no value".into()))
                        .or_default() += 1;
                }
            },
            None => *without.entry("not computed".into()).or_default() += 1,
        }
    }
    if !report.failures.is_empty() {
        *without.entry("realisation failed".into()).or_default() += report.failures.len();
    }
    (values, without)
}

fn quantile(values: &[f64], p: f64) -> f64 {
    mantra_types::quantile::quantile(values, p, mantra_types::quantile::QuantileType::Type7)
        .0
        .expect("a non-empty sample")
}

/// The ratio of each scenario's metrics to the reference scenario's, as forest rows: the median
/// ratio with the central `level` interval of the realisations' ratios (Hyndman-Fan type 7), the
/// ratios as each row's draws, one row per scenario and the metrics as its series. Realisations
/// without a value stay in the counts: a row with any is not qualified, its reason named.
pub fn exposure_rows(
    sources: &[MetricSource],
    reference: &str,
    metrics: &[String],
    level: f64,
    pairing: Pairing,
) -> Result<(Vec<ForestRow>, Vec<String>), String> {
    if !(level > 0.0 && level < 1.0) {
        return Err(format!("the level {level} is not in (0, 1)"));
    }
    let base = sources
        .iter()
        .find(|s| s.label == reference)
        .ok_or_else(|| format!("no source is labelled `{reference}`"))?;
    let metrics: Vec<String> = if metrics.is_empty() {
        first_appearance(base.report.request.metrics.iter().map(|m| m.id.clone()))
    } else {
        metrics.to_vec()
    };
    if pairing == Pairing::ByRealisation {
        for s in sources {
            let seeds = (
                s.report.provenance.rng_seed,
                base.report.provenance.rng_seed,
            );
            if seeds.0.is_none() || seeds.0 != seeds.1 {
                return Err(format!(
                    "`{}` and `{reference}` are not from one seed ({:?} and {:?}): their realisations cannot be paired",
                    s.label, seeds.0, seeds.1
                ));
            }
        }
    }
    let alpha = (1.0 - level) / 2.0;
    let mut rows = Vec::new();
    let mut notes = Vec::new();
    for metric in &metrics {
        let (base_values, _) = metric_values(base.report, metric);
        if base_values.is_empty() {
            return Err(format!("`{reference}` has no value of `{metric}`"));
        }
        let base_only: Vec<f64> = base_values.iter().map(|(_, v)| *v).collect();
        let median = quantile(&base_only, 0.5);
        if median == 0.0 {
            return Err(format!(
                "the median of `{reference}`'s `{metric}` is zero: no ratio is defined"
            ));
        }
        let base_map: std::collections::BTreeMap<&RealisationKey, f64> =
            base_values.iter().map(|(k, v)| (k, *v)).collect();
        for s in sources {
            let (values, without) = metric_values(s.report, metric);
            let total = s.report.results.len() + s.report.failures.len();
            let ratios: Vec<f64> = match pairing {
                Pairing::ReferenceMedian => values.iter().map(|(_, v)| v / median).collect(),
                Pairing::ByRealisation => {
                    let mut out = Vec::new();
                    let mut unpaired = 0;
                    for (k, v) in &values {
                        match base_map.get(k).filter(|b| **b != 0.0) {
                            Some(b) => out.push(v / b),
                            None => unpaired += 1,
                        }
                    }
                    if unpaired > 0 {
                        return Err(format!(
                            "{unpaired} realisations of `{}`'s `{metric}` have no partner in `{reference}`",
                            s.label
                        ));
                    }
                    out
                }
            };
            let missing: usize = without.values().sum();
            if ratios.is_empty() {
                notes.push(format!("{} {metric}: no realisation has a value", s.label));
                continue;
            }
            let qualification = if missing == 0 {
                crate::Qualification::Qualified
            } else {
                crate::Qualification::Unqualified {
                    reason: format!(
                        "{missing} of {total} realisations have no value ({})",
                        without
                            .iter()
                            .map(|(k, n)| format!("{k}: {n}"))
                            .collect::<Vec<_>>()
                            .join(", ")
                    ),
                }
            };
            let over = match pairing {
                Pairing::ReferenceMedian => format!("the median of {reference}'s"),
                Pairing::ByRealisation => format!("{reference}'s of the same realisation"),
            };
            rows.push(ForestRow {
                item: s.label.clone(),
                series: metric.clone(),
                panel: None,
                estimate: quantile(&ratios, 0.5),
                interval: Some((quantile(&ratios, alpha), quantile(&ratios, 1.0 - alpha))),
                definition: IntervalDefinition {
                    description: format!(
                        "median and central {:.0}% of {} realisations' {metric} over {over} (Hyndman-Fan type 7)",
                        100.0 * level,
                        ratios.len()
                    ),
                    source: Some("derived metric report".into()),
                    level: Some(level),
                    scale: Some(format!("ratio to {reference}")),
                    qualification,
                },
                density: Some(RowDensity::Draws {
                    description: format!("each scenario's realisations' ratios to {reference}"),
                    values: ratios,
                }),
            });
        }
    }
    Ok((rows, notes))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Qualification;
    use mantra_engine::derived_metrics::DerivedMetricReport;

    fn row(item: &str, series: &str, estimate: f64, density: Option<RowDensity>) -> ForestRow {
        ForestRow {
            item: item.into(),
            series: series.into(),
            panel: None,
            estimate,
            interval: Some((estimate * 0.8, estimate * 1.25)),
            definition: IntervalDefinition::described(format!("{series}'s interval")),
            density,
        }
    }

    fn draws(centre: f64) -> Option<RowDensity> {
        Some(RowDensity::Draws {
            values: (0..200)
                .map(|i| centre * (1.0 + 0.1 * mantra_types::math::sin(i as f64)))
                .collect(),
            description: "200 draws".into(),
        })
    }

    #[test]
    fn overlaid_series_are_dodged_coloured_rows_over_the_band_with_their_half_eyes() {
        let rows = vec![
            row("WT < 60", "AUC", 1.3, draws(1.3)),
            row("WT < 60", "Cmax", 1.2, draws(1.2)),
            row("WT >= 90", "AUC", 0.7, draws(0.7)),
            row(
                "WT >= 90",
                "Cmax",
                0.8,
                Some(RowDensity::ImpliedNormal {
                    mean: 0.8,
                    standard_deviation: 0.05,
                }),
            ),
        ];
        let mut request =
            ForestRequest::new(Scale::continuous("ratio").with_transform(Transform::Log10));
        request.reference = Some(1.0);
        request.band = Some(Band {
            from: 0.8,
            to: 1.25,
            label: "no effect".into(),
        });
        request.half_eye = true;
        let figure = forest("f", &rows, &request).unwrap();
        assert!(
            figure.problems(&[]).is_empty(),
            "{:?}",
            figure.problems(&[])
        );
        // The band is drawn first, the estimates last.
        assert!(matches!(
            figure.layers[0].geom,
            Geom::Reference {
                line: ReferenceLine::VerticalBand { .. }
            }
        ));
        let estimates: Vec<_> = figure
            .layers
            .iter()
            .filter(|l| l.role == SeriesRole::Estimate)
            .collect();
        assert_eq!(
            estimates
                .iter()
                .map(|l| l.name.as_str())
                .collect::<Vec<_>>(),
            ["AUC", "Cmax"]
        );
        assert_eq!(figure.layers.last().unwrap().role, SeriesRole::Estimate);
        // Two series in a row: 0.4 band widths apart, centred on the row, the first on top.
        let dodge = |l: &crate::Layer| {
            figure
                .table(l.table.as_ref().unwrap())
                .unwrap()
                .column("dodge")
                .unwrap()
                .values
                .number_at(0)
                .unwrap()
        };
        assert!(
            (dodge(estimates[0]) - 0.2).abs() < 1e-12 && (dodge(estimates[1]) + 0.2).abs() < 1e-12
        );
        // Each half-eye is in its series' colour and reaches 0.9 of its slot above its row.
        let halves: Vec<_> = figure
            .layers
            .iter()
            .filter(|l| l.geom == Geom::Polygon)
            .collect();
        assert_eq!(halves.len(), 2);
        assert_eq!(
            halves[0].attached_to.as_deref(),
            Some(estimates[0].id.as_str())
        );
        let top = figure
            .table(halves[0].table.as_ref().unwrap())
            .unwrap()
            .column("height")
            .unwrap();
        let peak = (0..top.values.len())
            .filter_map(|r| top.values.number_at(r))
            .fold(f64::MIN, f64::max);
        assert!((peak - (0.2 + 0.9 * 0.4)).abs() < 1e-9, "{peak}");
        assert!(
            figure
                .notes
                .iter()
                .any(|n| n.starts_with("1 half-eyes are the normal their interval implies")),
            "{:?}",
            figure.notes
        );
        assert!(figure
            .notes
            .iter()
            .any(|n| n.contains("no effect (0.8 to 1.25)")));
    }

    #[test]
    fn panels_split_series_or_items_and_conflicting_splits_are_refused() {
        let rows = vec![
            row("CL", "base", 2.0, None),
            row("CL", "final", 2.2, None),
            row("V", "base", 30.0, None),
        ];
        let mut request = ForestRequest::new(Scale::continuous("estimate"));
        request.layout = ForestLayout::Panels;
        let by_series = forest("f", &rows, &request).unwrap();
        assert_eq!(by_series.panels().len(), 2);
        assert!(by_series
            .notes
            .iter()
            .any(|n| n == "not estimated by final: V"));
        request.layout = ForestLayout::Overlay;
        request.items = ItemAxes::PerItem;
        let by_item = forest("f", &rows, &request).unwrap();
        assert!(
            by_item.problems(&[]).is_empty(),
            "{:?}",
            by_item.problems(&[])
        );
        assert!(matches!(
            by_item.facet,
            Some(Facet::Wrap {
                scales: FacetScales::FreeX,
                ..
            })
        ));
        assert_eq!(by_item.panels().len(), 2);
        request.layout = ForestLayout::Panels;
        assert!(forest("f", &rows, &request).is_err());
    }

    #[test]
    fn a_half_eye_that_would_leave_the_log_scale_is_named_not_cut() {
        let rows = vec![row(
            "a",
            "s",
            1.0,
            Some(RowDensity::ImpliedNormal {
                mean: 1.0,
                standard_deviation: 0.5,
            }),
        )];
        let mut request =
            ForestRequest::new(Scale::continuous("ratio").with_transform(Transform::Log10));
        request.half_eye = true;
        let figure = forest("f", &rows, &request).unwrap();
        assert!(figure.layers.iter().all(|l| l.geom != Geom::Polygon));
        assert!(
            figure.notes.iter().any(|n| n
                == "half-eyes not drawn (implied normal reaches zero, off the log scale): s a"),
            "{:?}",
            figure.notes
        );
    }

    fn report() -> DerivedMetricReport {
        serde_json::from_slice(
            &std::fs::read(concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/../../validation/derived_metrics/reports/oral_population.json"
            ))
            .unwrap(),
        )
        .unwrap()
    }

    #[test]
    fn exposure_ratios_pair_by_realisation_or_divide_by_the_reference_median() {
        let base = report();
        let mut doubled = base.clone();
        for r in doubled.results.iter_mut() {
            for m in r.metrics.iter_mut() {
                m.value = m.value.map(|v| 2.0 * v);
            }
        }
        let sources = [
            MetricSource {
                label: "reference".into(),
                report: &base,
            },
            MetricSource {
                label: "double".into(),
                report: &doubled,
            },
        ];
        let metrics = vec!["auc_0_24".to_string()];
        let (paired, _) =
            exposure_rows(&sources, "reference", &metrics, 0.9, Pairing::ByRealisation).unwrap();
        let double = paired.iter().find(|r| r.item == "double").unwrap();
        // Every realisation is exactly twice its partner.
        assert!((double.estimate - 2.0).abs() < 1e-12);
        assert_eq!(
            double
                .interval
                .map(|(a, b)| ((a - 2.0).abs() < 1e-12, (b - 2.0).abs() < 1e-12)),
            Some((true, true))
        );
        assert_eq!(double.definition.qualification, Qualification::Qualified);
        let (median, _) = exposure_rows(
            &sources,
            "reference",
            &metrics,
            0.9,
            Pairing::ReferenceMedian,
        )
        .unwrap();
        let reference = median.iter().find(|r| r.item == "reference").unwrap();
        assert!(
            (reference.estimate - 1.0).abs() < 1e-12,
            "the reference's median ratio is one"
        );
        let (lo, hi) = reference.interval.unwrap();
        assert!(lo < 1.0 && hi > 1.0, "its realisations spread about it");
        // A realisation without a value stays in the count and unqualifies the row.
        let mut missing = doubled.clone();
        missing.results[0].metrics[0].value = None;
        missing.results[0].metrics[0].status =
            mantra_engine::derived_metrics::MetricStatus::NonFinite;
        let sources = [
            MetricSource {
                label: "reference".into(),
                report: &base,
            },
            MetricSource {
                label: "gap".into(),
                report: &missing,
            },
        ];
        let (rows, _) = exposure_rows(
            &sources,
            "reference",
            &metrics,
            0.9,
            Pairing::ReferenceMedian,
        )
        .unwrap();
        let gap = rows.iter().find(|r| r.item == "gap").unwrap();
        assert!(
            matches!(&gap.definition.qualification, Qualification::Unqualified { reason } if reason.starts_with("1 of 4000 realisations have no value")),
            "{:?}",
            gap.definition.qualification
        );
        // Another seed's realisations are not partners.
        let mut reseeded = doubled;
        reseeded.provenance.rng_seed = Some(1);
        let sources = [
            MetricSource {
                label: "reference".into(),
                report: &base,
            },
            MetricSource {
                label: "other".into(),
                report: &reseeded,
            },
        ];
        let error = exposure_rows(&sources, "reference", &metrics, 0.9, Pairing::ByRealisation)
            .unwrap_err();
        assert!(error.contains("are not from one seed"), "{error}");
    }
}
