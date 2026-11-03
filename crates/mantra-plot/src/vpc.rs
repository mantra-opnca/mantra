//! VPC figures (issue #87, slice 3) from a `mantra.vpc-summary/v1alpha1`: nothing is computed
//! here, the summary's statistics are drawn. Independently toggleable layers: the simulated
//! interval of each percentile (a ribbon), the simulated median of each percentile (a dashed
//! line), the observed percentile (a solid line with its points), and the compared records
//! themselves; a stratified check draws one panel per stratum or overlays the strata in colours. A corrected check is titled as
//! such, and every interval says which percentile, how many replicates and whether every
//! simulated value was there.

use crate::{
    builder, Column, ColumnRole, DataTable, EmptyPanels, Facet, FacetScales, FacetVariable, Figure,
    Geom, IntervalDefinition, Layer, Mapping, Qualification, Scale, SeriesRole, StatRecord,
};
use mantra_predictive_check::vpc::{
    Bandwidth, BinlessMethod, Binning, Lambda, VpcSummary, XVariable,
};
use serde_json::json;
use std::collections::BTreeMap;

fn kind_title(summary: &VpcSummary) -> &'static str {
    match summary.kind.as_str() {
        "pcvpc" => "Prediction-corrected VPC",
        "rcvpc" => "Reference-corrected VPC",
        _ => "VPC",
    }
}

fn percent(p: f64) -> String {
    let v = 100.0 * p;
    if (v - v.round()).abs() < 1e-9 {
        format!("{}", v.round() as i64)
    } else {
        format!("{v}")
    }
}

/// What a binless check smoothed with, said once: the method and, per stratum, its bandwidth or
/// each percentile's smoothing parameter.
fn binless_note(summary: &VpcSummary) -> String {
    let per_stratum: Vec<String> = summary
        .strata
        .iter()
        .filter_map(|s| {
            let smoothing = s.smoothing.as_ref()?;
            let what = match smoothing.bandwidth {
                Some(h) => format!(
                    "bandwidth {}{}",
                    round(h),
                    summary
                        .time_unit
                        .as_ref()
                        .map(|u| format!(" {u}"))
                        .unwrap_or_default()
                ),
                None if smoothing
                    .lambdas
                    .windows(2)
                    .all(|w| w[0].lambda == w[1].lambda) =>
                {
                    format!(
                        "lambda {}",
                        smoothing
                            .lambdas
                            .first()
                            .map_or("none".into(), |l| round(l.lambda))
                    )
                }
                None => format!(
                    "lambda {}",
                    smoothing
                        .lambdas
                        .iter()
                        .map(|l| format!("{} ({}th)", round(l.lambda), percent(l.probability)))
                        .collect::<Vec<_>>()
                        .join(", ")
                ),
            };
            Some(if summary.strata.len() > 1 {
                format!("{}: {what}", s.name)
            } else {
                what
            })
        })
        .collect();
    let method = match &summary.request.binning {
        Binning::Binless {
            method: BinlessMethod::KernelQuantile { .. },
            ..
        } => "Gaussian-kernel weighted quantiles",
        _ => "additive quantile regression",
    };
    let chosen = match &summary.request.binning {
        Binning::Binless {
            method:
                BinlessMethod::AdditiveQuantileRegression {
                    lambda: Lambda::Aic { .. },
                },
            ..
        } => ", chosen by AIC on the observed records",
        Binning::Binless {
            method:
                BinlessMethod::KernelQuantile {
                    bandwidth: Bandwidth::Silverman,
                },
            ..
        } => " (Silverman's rule)",
        _ => "",
    };
    format!("binless: {method}; {}{chosen}", per_stratum.join("; "))
}

fn round(v: f64) -> String {
    let s = format!("{v:.3}");
    s.trim_end_matches('0').trim_end_matches('.').to_string()
}

/// Every interval of a check is qualified unless a simulated value is absent (a failed subject
/// simulation, kept in the denominator).
fn qualification(summary: &VpcSummary) -> Qualification {
    let absent: usize = summary.strata.iter().map(|s| s.simulated_absent).sum();
    if absent == 0 {
        Qualification::Qualified
    } else {
        Qualification::Unqualified {
            reason: format!(
                "{absent} simulated values absent (failed subject simulations), kept in the denominator"
            ),
        }
    }
}

/// How a stratified check's strata are laid out.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum StrataLayout {
    /// One panel per stratum.
    #[default]
    Panels,
    /// Every stratum in one panel, each in its own colour.
    Overlay,
}

/// What a VPC figure draws besides its statistics.
#[derive(Debug, Clone, Default)]
pub struct VpcFigure {
    /// The events' time unit and the endpoint's unit, where known.
    pub x_unit: Option<String>,
    pub y_unit: Option<String>,
    /// The compared records themselves, beneath the statistics.
    pub points: bool,
    pub layout: StrataLayout,
}

/// The figure of a VPC summary.
pub fn vpc_figure(summary: &VpcSummary, options: &VpcFigure) -> Figure {
    let (x_unit, y_unit, raw_points) = (
        options.x_unit.clone(),
        options.y_unit.clone(),
        options.points,
    );
    let x_label = match summary.request.x {
        XVariable::Time => "Time",
        XVariable::TimeAfterDose => "Time after dose",
    };
    let y_label = match summary.kind.as_str() {
        "pcvpc" => format!("Prediction-corrected {}", summary.endpoint),
        "rcvpc" => format!("Reference-corrected {}", summary.endpoint),
        _ => summary.endpoint.clone(),
    };
    let mut figure = Figure::new(
        format!("{} · {}", kind_title(summary), summary.endpoint),
        Scale::continuous(x_label).with_unit(x_unit),
        Scale::continuous(y_label).with_unit(y_unit),
    );
    builder::stamp(&mut figure, "vpc");
    figure.analysis = Some(summary.kind.clone());
    let strata: Vec<String> = summary.strata.iter().map(|s| s.name.clone()).collect();
    let stratified = summary.request.stratify.is_some();
    let binless = matches!(summary.request.binning, Binning::Binless { .. });
    let where_ = if binless { "grid point" } else { "bin" };
    if binless {
        figure.notes.push(binless_note(summary));
    }
    let overlaid = stratified && options.layout == StrataLayout::Overlay && strata.len() > 1;
    // Overlaid strata take their colour from the stratum column.
    let colour = |mapping: Mapping| Mapping {
        fill: overlaid.then(|| "stratum".to_string()),
        ..mapping
    };
    let stratum_column = |names: Vec<String>| {
        let codes = names
            .iter()
            .map(|n| strata.iter().position(|s| s == n).map(|i| i as u32))
            .collect();
        Column::category("stratum", strata.clone(), codes)
    };
    let qualification = qualification(summary);
    let stat = |what: &str| {
        StatRecord {
        transform: "vpc".into(),
        algorithm: Some(format!(
            "{what}: each replicate's percentiles per bin, then their median and {}% interval across replicates (Hyndman-Fan type {})",
            percent(summary.request.interval),
            summary.request.quantile_type.number()
        )),
        parameters: BTreeMap::from([
            ("binning".to_string(), serde_json::to_value(&summary.request.binning).expect("serializes")),
            ("correction".to_string(), serde_json::to_value(&summary.request.correction).expect("serializes")),
            ("replicates".to_string(), json!(summary.replicates)),
            ("request_digest".to_string(), json!(summary.request_digest)),
        ]),
        source_table: None,
    }
    };
    // The outer percentiles share one style and the median another (the convention of VPCs);
    // each simulated median is dashed in its interval's colour, the observed percentiles are ink.
    let outer: Vec<String> = summary
        .request
        .quantiles
        .iter()
        .filter(|p| **p != 0.5)
        .map(|p| format!("{}th", percent(*p)))
        .collect();
    let outer_name = format!(
        "simulated {} percentile{}",
        match outer.as_slice() {
            [] => String::new(),
            [one] => one.clone(),
            [init @ .., last] => format!("{} and {last}", init.join(", ")),
        },
        if outer.len() > 1 { "s" } else { "" }
    );
    let (mut ribbons, mut medians, mut observeds) = (Vec::new(), Vec::new(), Vec::new());
    for (i, &p) in summary.request.quantiles.iter().enumerate() {
        let (mut x, mut lo, mut med, mut hi, mut obs, mut st) = (
            Vec::new(),
            Vec::new(),
            Vec::new(),
            Vec::new(),
            Vec::new(),
            Vec::new(),
        );
        let mut undefined = 0usize;
        let mut few_replicates = 0usize;
        for stratum in &summary.strata {
            for bin in &stratum.bins {
                let sim = &bin.simulated[i];
                x.push(bin.x);
                lo.push(sim.lower);
                med.push(sim.median);
                hi.push(sim.upper);
                obs.push(bin.observed[i].value);
                st.push(stratum.name.clone());
                if bin.observed[i].value.is_none() {
                    undefined += 1;
                }
                if sim.defined_replicates < summary.replicates {
                    few_replicates += 1;
                }
            }
        }
        let table = format!("p{i}");
        let mut t = DataTable::new(&table)
            .with(Column::finite("x", x))
            .with(Column::number("lower", lo))
            .with(Column::number("median", med))
            .with(Column::number("upper", hi))
            .with(Column::number("observed", obs));
        if stratified {
            t = t.with(stratum_column(st.clone()));
        }
        t = t.with(Column::text(
            "stratum_group",
            ColumnRole::Value,
            st.into_iter().map(Some).collect(),
        ));
        figure.tables.push(t);
        let simulated_name = if p == 0.5 {
            "simulated median".to_string()
        } else {
            outer_name.clone()
        };
        let mut ribbon = Layer::new(
            format!("interval{i}"),
            simulated_name.clone(),
            SeriesRole::SimulatedStatistic,
            Geom::Ribbon,
        );
        ribbon.table = Some(table.clone());
        ribbon.mapping = colour(Mapping {
            x: Some("x".into()),
            ymin: Some("lower".into()),
            ymax: Some("upper".into()),
            group: Some("stratum_group".into()),
            ..Mapping::default()
        });
        ribbon.interval = Some(IntervalDefinition {
            description: format!(
                "{}% interval of each percentile over {} replicates, their median dashed",
                percent(summary.request.interval),
                summary.replicates
            ),
            source: Some("simulation replicates".into()),
            level: Some(summary.request.interval),
            scale: Some(summary.kind.clone()),
            qualification: qualification.clone(),
        });
        ribbon.stat = stat("simulated percentile interval");
        let mut median = Layer::new(
            format!("median{i}"),
            simulated_name,
            SeriesRole::SimulatedStatistic,
            Geom::Line,
        );
        median.table = Some(table.clone());
        median.mapping = colour(Mapping {
            x: Some("x".into()),
            y: Some("median".into()),
            group: Some("stratum_group".into()),
            ..Mapping::default()
        });
        median.stat = stat("median of the replicates' percentile");
        median.in_legend = false;
        let mut observed = Layer::new(
            format!("observed{i}"),
            "observed percentiles",
            SeriesRole::ObservedStatistic,
            Geom::Line,
        );
        observed.table = Some(table.clone());
        observed.mapping = colour(Mapping {
            x: Some("x".into()),
            y: Some("observed".into()),
            group: Some("stratum_group".into()),
            ..Mapping::default()
        });
        observed.stat = stat("observed percentile");
        let mut observed_points = Layer::new(
            format!("observed_points{i}"),
            "observed percentiles",
            SeriesRole::ObservedStatistic,
            Geom::Point,
        );
        observed_points.table = Some(table);
        observed_points.mapping = colour(Mapping::xy("x", "observed"));
        observed_points.in_legend = false;
        ribbons.push(ribbon);
        medians.push(median);
        // A binless curve is drawn as a curve: its grid points carry no marks.
        if binless {
            observeds.push(observed);
        } else {
            observeds.extend([observed, observed_points]);
        }
        if undefined > 0 {
            figure.notes.push(format!(
                "observed {}th percentile undefined at {undefined} {where_}{} (too few records, or among censored records)",
                percent(p),
                if undefined == 1 { "" } else { "s" }
            ));
        }
        if few_replicates > 0 {
            figure.notes.push(format!(
                "simulated {}th percentile defined in fewer than {} replicates at {few_replicates} {where_}{}",
                percent(p),
                summary.replicates,
                if few_replicates == 1 { "" } else { "s" }
            ));
        }
    }
    figure.layers.extend(ribbons);
    figure.layers.extend(medians);
    figure.layers.extend(observeds);
    if raw_points {
        let (mut x, mut y, mut subject, mut row, mut st) =
            (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new());
        let mut censored = 0usize;
        for stratum in &summary.strata {
            for p in &stratum.points {
                if p.censored {
                    censored += 1;
                    continue;
                }
                x.push(p.x);
                y.push(p.value);
                subject.push(Some(p.subject.clone()));
                row.push(Some(p.source_row as f64));
                st.push(stratum.name.clone());
            }
        }
        let mut t = DataTable::new("records")
            .with(Column::finite("x", x))
            .with(Column::number("y", y))
            .with(Column::text("subject", ColumnRole::Subject, subject))
            .with(Column::number("source_row", row).with_role(ColumnRole::SourceRow));
        if stratified {
            t = t.with(stratum_column(st));
        }
        figure.tables.push(t);
        let mut points = Layer::new(
            "records",
            "observed records",
            SeriesRole::Observed,
            Geom::Point,
        );
        points.table = Some("records".into());
        points.mapping = colour(Mapping::xy("x", "y"));
        points.opacity = Some(0.35);
        // Drawn first, beneath the statistics.
        figure.layers.insert(0, points);
        if censored > 0 {
            figure.notes.push(format!("{censored} censored records are not drawn as points; they count in every percentile"));
        }
    }
    if overlaid {
        figure.fill = Some(crate::ColorScale::Discrete {
            label: summary
                .request
                .stratify
                .as_ref()
                .map(|s| s.covariate.clone())
                .unwrap_or_default(),
            levels: strata.clone(),
        });
    } else if stratified {
        figure.facet = Some(Facet::Wrap {
            variables: vec![FacetVariable {
                column: "stratum".into(),
                label: summary
                    .request
                    .stratify
                    .as_ref()
                    .map(|s| s.covariate.clone())
                    .unwrap_or_default(),
                levels: strata.clone(),
            }],
            columns: 2,
            scales: FacetScales::Fixed,
            empty: EmptyPanels::Show,
        });
    }
    if let mantra_predictive_check::vpc::Correction::Reference {
        reference_description,
        variability,
    } = &summary.request.correction
    {
        figure.notes.push(format!(
            "reference: {reference_description}{}",
            if *variability {
                "; variability corrected"
            } else {
                ""
            }
        ));
    }
    figure.notes.extend(summary.notes.iter().cloned());
    if !summary.other_states.is_empty() {
        figure.notes.push(format!(
            "not compared: {}",
            summary
                .other_states
                .iter()
                .map(|(k, v)| format!("{v} {k}"))
                .collect::<Vec<_>>()
                .join(", ")
        ));
    }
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

/// The fraction of records below the limit per bin, observed against the simulated interval:
/// `None` where nothing in the check is censored. Strata are laid out as `options` says.
pub fn censored_fraction_figure(summary: &VpcSummary, options: &VpcFigure) -> Option<Figure> {
    let any = summary
        .strata
        .iter()
        .flat_map(|s| &s.bins)
        .any(|b| b.censored_fraction.is_some());
    if !any {
        return None;
    }
    let mut figure = Figure::new(
        format!("Censored fraction · {}", summary.endpoint),
        Scale::continuous(match summary.request.x {
            XVariable::Time => "Time",
            XVariable::TimeAfterDose => "Time after dose",
        })
        .with_unit(options.x_unit.clone()),
        Scale::Continuous {
            label: "fraction below the limit".into(),
            unit: None,
            transform: crate::Transform::Linear,
            limits: Some([0.0, 1.0]),
            breaks: None,
            reverse: false,
        },
    );
    builder::stamp(&mut figure, "vpc_censored_fraction");
    figure.analysis = Some(summary.kind.clone());
    let strata: Vec<String> = summary.strata.iter().map(|s| s.name.clone()).collect();
    let stratified = summary.request.stratify.is_some() && strata.len() > 1;
    let overlaid = stratified && options.layout == StrataLayout::Overlay;
    let covariate = summary
        .request
        .stratify
        .as_ref()
        .map(|s| s.covariate.clone())
        .unwrap_or_default();
    let (mut x, mut lo, mut med, mut hi, mut obs, mut codes) = (
        Vec::new(),
        Vec::new(),
        Vec::new(),
        Vec::new(),
        Vec::new(),
        Vec::new(),
    );
    // A bin with nothing censored on either side has a fraction of zero on both.
    for (k, stratum) in summary.strata.iter().enumerate() {
        for bin in &stratum.bins {
            let f = bin.censored_fraction.as_ref();
            x.push(bin.x);
            lo.push(f.map(|f| f.simulated_lower).or(Some(0.0)));
            med.push(f.map(|f| f.simulated_median).or(Some(0.0)));
            hi.push(f.map(|f| f.simulated_upper).or(Some(0.0)));
            obs.push(f.map(|f| f.observed).or(Some(0.0)));
            codes.push(Some(k as u32));
        }
    }
    figure.tables.push(
        DataTable::new("fraction")
            .with(Column::finite("x", x))
            .with(Column::number("lower", lo))
            .with(Column::number("median", med))
            .with(Column::number("upper", hi))
            .with(Column::number("observed", obs))
            .with(Column::category("stratum", strata.clone(), codes)),
    );
    let mapping = |m: Mapping| Mapping {
        group: Some("stratum".into()),
        fill: overlaid.then(|| "stratum".to_string()),
        ..m
    };
    let mut ribbon = Layer::new(
        "interval",
        "simulated fraction",
        SeriesRole::SimulatedStatistic,
        Geom::Ribbon,
    );
    ribbon.table = Some("fraction".into());
    ribbon.mapping = mapping(Mapping {
        x: Some("x".into()),
        ymin: Some("lower".into()),
        ymax: Some("upper".into()),
        ..Mapping::default()
    });
    ribbon.interval = Some(IntervalDefinition {
        description: format!(
            "{}% interval of the replicates' censored fraction over {} replicates",
            percent(summary.request.interval),
            summary.replicates
        ),
        source: Some("simulation replicates".into()),
        level: Some(summary.request.interval),
        scale: None,
        qualification: qualification(summary),
    });
    let mut observed = Layer::new(
        "observed",
        "observed fraction",
        SeriesRole::ObservedStatistic,
        Geom::Line,
    );
    observed.table = Some("fraction".into());
    observed.mapping = mapping(Mapping {
        x: Some("x".into()),
        y: Some("observed".into()),
        ..Mapping::default()
    });
    figure.layers.extend([ribbon, observed]);
    if overlaid {
        figure.fill = Some(crate::ColorScale::Discrete {
            label: covariate,
            levels: strata,
        });
    } else if stratified {
        figure.facet = Some(Facet::Wrap {
            variables: vec![FacetVariable {
                column: "stratum".into(),
                label: covariate,
                levels: strata,
            }],
            columns: 2,
            scales: FacetScales::Fixed,
            empty: EmptyPanels::Show,
        });
    }
    figure.provenance.model_semantic_hash = summary.sources.get("model_hash").cloned();
    figure.provenance.events_fingerprint = summary.sources.get("events_fingerprint").cloned();
    figure.provenance.request_digest = Some(summary.request_digest.clone());
    figure.provenance.endpoint = Some(summary.endpoint.clone());
    Some(figure)
}

#[cfg(test)]
mod tests {
    use super::*;
    use mantra_engine::PredictionRecordState;
    use mantra_predictive_check::records::{CheckRecord, RecordKey, SimulatedValue};
    use mantra_predictive_check::vpc::{
        summarize, Binning, Correction, FailurePolicy, Stratify, VpcInputs, VpcRequest,
        VPC_REQUEST_SCHEMA,
    };
    use mantra_types::quantile::QuantileType;
    use std::collections::BTreeMap;

    /// Two strata of four subjects each, observed at t = 1, 2, 4; replicate k adds k / 10.
    fn summary(stratified: bool, censor_below: Option<f64>, absent: bool) -> VpcSummary {
        let mut records = Vec::new();
        let mut strata = BTreeMap::new();
        for s in 0..8 {
            for (j, t) in [1.0, 2.0, 4.0].into_iter().enumerate() {
                let value = 1.0 + s as f64 * 0.5 + j as f64;
                let censored = censor_below.is_some_and(|l| value < l);
                let r = CheckRecord {
                    subject: format!("s{s}"),
                    source_row: s * 3 + j,
                    endpoint: "DV".into(),
                    time: t,
                    pred: 2.0,
                    state: if censored {
                        PredictionRecordState::Censored
                    } else {
                        PredictionRecordState::Observed
                    },
                    value: (!censored).then_some(value),
                    lloq: censored.then(|| censor_below.unwrap()),
                    uloq: None,
                };
                if stratified {
                    strata.insert(
                        r.key(),
                        if s < 4 { "WT < 70" } else { "WT >= 70" }.to_string(),
                    );
                }
                records.push(r);
            }
        }
        let x: BTreeMap<RecordKey, f64> = records.iter().map(|r| (r.key(), r.time)).collect();
        let simulated: BTreeMap<RecordKey, Vec<SimulatedValue>> = records
            .iter()
            .enumerate()
            .map(|(i, r)| {
                let base = 1.0 + (i / 3) as f64 * 0.5 + (i % 3) as f64;
                (
                    r.key(),
                    (0..10)
                        .map(|k| {
                            if absent && i == 0 && k == 3 {
                                SimulatedValue::Absent
                            } else {
                                SimulatedValue::Value(base + k as f64 / 10.0)
                            }
                        })
                        .collect(),
                )
            })
            .collect();
        let request = VpcRequest {
            schema_version: VPC_REQUEST_SCHEMA.into(),
            endpoint: None,
            x: XVariable::Time,
            binning: Binning::DistinctX { maximum: 10 },
            quantiles: vec![0.05, 0.5, 0.95],
            quantile_type: QuantileType::Type7,
            interval: 0.9,
            stratify: stratified.then(|| Stratify {
                covariate: "WT".into(),
                breaks: Some(vec![70.0]),
            }),
            select: None,
            correction: Correction::None,
            simulated_lloq: censor_below,
            minimum_records: 2,
            design_assumptions: "as recorded".into(),
            failure_policy: FailurePolicy::KeepInDenominator,
        };
        summarize(
            &request,
            "DV",
            &VpcInputs {
                records: &records,
                x: &x,
                strata: &strata,
                simulated: &simulated,
                replicates: 10,
                reference_pred: None,
                reference_simulated: None,
            },
        )
        .unwrap()
    }

    fn names(figure: &Figure) -> Vec<String> {
        let mut out: Vec<String> = Vec::new();
        for l in figure.layers.iter().filter(|l| l.in_legend) {
            if !out.contains(&l.name) {
                out.push(l.name.clone());
            }
        }
        out
    }

    #[test]
    fn the_outer_percentiles_share_a_style_the_median_another_and_observed_are_drawn_last() {
        let figure = vpc_figure(&summary(false, None, false), &VpcFigure::default());
        assert!(
            figure.problems(&[]).is_empty(),
            "{:?}",
            figure.problems(&[])
        );
        assert_eq!(
            names(&figure),
            [
                "simulated 5th and 95th percentiles",
                "simulated median",
                "observed percentiles"
            ]
        );
        // Ribbons, then the simulated medians, then the observed percentiles on top.
        let geoms: Vec<&str> = figure.layers.iter().map(|l| l.geom.name()).collect();
        assert_eq!(&geoms[..3], ["ribbon"; 3]);
        assert_eq!(&geoms[3..6], ["line"; 3]);
        // Each simulated median line is named as its interval, so it takes its colour.
        assert_eq!(figure.layers[3].name, figure.layers[0].name);
        assert_eq!(figure.layers[4].name, figure.layers[1].name);
        assert!(figure.facet.is_none() && figure.fill.is_none());
        assert_eq!(
            figure.layers[0].interval.as_ref().unwrap().qualification,
            Qualification::Qualified
        );
    }

    #[test]
    fn strata_are_panels_or_overlaid_in_colours() {
        let s = summary(true, None, false);
        let panels = vpc_figure(&s, &VpcFigure::default());
        assert!(matches!(panels.facet, Some(Facet::Wrap { .. })));
        assert!(panels.layers.iter().all(|l| l.mapping.fill.is_none()));
        let overlaid = vpc_figure(
            &s,
            &VpcFigure {
                layout: StrataLayout::Overlay,
                points: true,
                ..VpcFigure::default()
            },
        );
        assert!(
            overlaid.problems(&[]).is_empty(),
            "{:?}",
            overlaid.problems(&[])
        );
        assert!(overlaid.facet.is_none());
        assert!(matches!(
            &overlaid.fill,
            Some(crate::ColorScale::Discrete { levels, .. }) if levels == &["WT < 70", "WT >= 70"]
        ));
        assert!(overlaid
            .layers
            .iter()
            .all(|l| l.mapping.fill.as_deref() == Some("stratum")));
        // The records lie beneath, faint.
        assert_eq!(overlaid.layers[0].id, "records");
        assert_eq!(overlaid.layers[0].opacity, Some(0.35));
    }

    #[test]
    fn an_absent_simulated_value_unqualifies_every_interval() {
        let figure = vpc_figure(&summary(false, None, true), &VpcFigure::default());
        let interval = figure.layers[0].interval.as_ref().unwrap();
        assert!(matches!(
            &interval.qualification,
            Qualification::Unqualified { reason } if reason.starts_with("1 simulated values absent")
        ));
    }

    #[test]
    fn the_censored_fraction_is_drawn_only_where_something_is_censored() {
        let options = VpcFigure::default();
        assert!(censored_fraction_figure(&summary(false, None, false), &options).is_none());
        let figure = censored_fraction_figure(&summary(true, Some(2.2), false), &options).unwrap();
        assert!(
            figure.problems(&[]).is_empty(),
            "{:?}",
            figure.problems(&[])
        );
        assert!(matches!(figure.facet, Some(Facet::Wrap { .. })));
        let observed = figure.tables[0].column("observed").unwrap();
        // At t = 1 the first stratum's values 1, 1.5, 2, 2.5: three of four below 2.2.
        assert_eq!(observed.values.number_at(0), Some(0.75));
    }
}
