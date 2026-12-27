//! NCA predictive check figures (issue #87, slice 3) from a `mantra.nca-check-summary/v1alpha1`:
//! nothing is recomputed, the summary's values are binned and drawn. One panel per metric (and
//! provider, where a metric is taken from two), each on its own scale. The two pictures, a
//! population statistic among the replicates' and each profile among its own simulations, are
//! `placement.rs`'s, which a derived-metric check's comparison view shares.

use crate::placement::{self, PercentilePanel, StatisticPanel, Study};
use crate::vpc_discrete::percent;
use crate::{builder, FacetScales, Figure, Qualification, Scale};
use mantra_predictive_check::nca::{NcaCheckSummary, NcaMetric, Statistic};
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

fn study<'a>(summary: &'a NcaCheckSummary, names: &'a [String]) -> Study<'a> {
    Study {
        analysis: "nca_check",
        column: "metric",
        label: "metric",
        names,
        units: "profiles",
        with_value: "estimable profiles",
        interval: summary.request.interval,
        quantile_type: summary.request.quantile_type,
        replicates: summary.replicates,
        request_digest: &summary.request_digest,
        qualification: qualification(summary),
    }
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

pub(crate) fn reasons(map: &BTreeMap<String, usize>) -> String {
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
    let study = study(summary, &names);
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
    let panels: Vec<StatisticPanel> = summary
        .metrics
        .iter()
        .map(|m| {
            let sim = &m.simulated[index];
            let obs = &m.observed[index];
            StatisticPanel {
                label: statistic.label(),
                values: sim.replicate_values.iter().flatten().copied().collect(),
                defined: sim.defined_replicates,
                median: sim.median,
                lower: sim.lower,
                upper: sim.upper,
                observed: obs.value,
                undefined: obs.undefined.clone(),
                percentile: sim.observed_percentile,
            }
        })
        .collect();
    if placement::draw_statistics(&mut figure, &study, &panels)? == 0 {
        return Err(format!(
            "the {} is undefined for every metric in every replicate: there is nothing to draw",
            statistic.label()
        ));
    }
    figure.facet = Some(study.facet(FacetScales::Free));
    denominator_notes(summary, &names, &mut figure);
    Ok(figure)
}

/// Each observed profile's percentile among its simulated values, a density histogram per metric
/// against the uniform.
pub fn percentiles_figure(summary: &NcaCheckSummary, bins: usize) -> Result<Figure, String> {
    let names = panel_names(summary);
    let study = study(summary, &names);
    let mut figure = base(
        summary,
        format!(
            "NCA check · each profile against its simulations · {}",
            summary.endpoint
        ),
        "Percentile of the observed profile among its simulations",
        "Density",
    );
    let panels: Vec<PercentilePanel> = summary
        .metrics
        .iter()
        .map(|m| PercentilePanel {
            values: m.profiles.iter().filter_map(|p| p.percentile).collect(),
            // The v1alpha1 summary records no ties.
            tied: 0,
        })
        .collect();
    if placement::draw_percentiles(&mut figure, &study, &panels, bins)? == 0 {
        return Err("no metric has a profile with an observed and simulated value".into());
    }
    figure.facet = Some(study.facet(FacetScales::FreeY));
    denominator_notes(summary, &names, &mut figure);
    Ok(figure)
}
