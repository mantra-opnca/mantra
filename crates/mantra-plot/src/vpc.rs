//! VPC figures (issue #87, slice 3) from a `mantra.vpc-summary/v1alpha1`: nothing is computed
//! here, the summary's statistics are drawn. Independently toggleable layers: the simulated
//! interval of each percentile (a ribbon), the simulated median of each percentile (a dashed
//! line), the observed percentile (a solid line with its points), and the compared records
//! themselves; a stratified check draws one panel per stratum or overlays the strata in colours. A corrected check is titled as
//! such, and every interval says which percentile, how many replicates and whether every
//! simulated value was there.

use crate::GroupLayout;
use crate::{
    builder, Column, ColumnRole, DataTable, FacetScales, Figure, Geom, IntervalDefinition, Layer,
    Mapping, Qualification, Scale, SeriesRole, StatRecord, Transform,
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

/// What a VPC figure draws besides its statistics.
#[derive(Debug, Clone, Default)]
pub struct VpcFigure {
    /// The events' time unit and the endpoint's unit, where known.
    pub x_unit: Option<String>,
    pub y_unit: Option<String>,
    /// The compared records themselves, beneath the statistics.
    pub points: bool,
    pub layout: GroupLayout,
    /// The y axis's transform (issue #395): linear by default, or `log10`, on which a value at or
    /// below zero has no place. The renderer leaves such a value out and counts it in a note per
    /// layer and panel; nothing is clipped.
    pub y_transform: Transform,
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
        Scale::continuous(y_label)
            .with_unit(y_unit)
            .with_transform(options.y_transform),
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
    let overlaid = stratified && options.layout == GroupLayout::Overlay && strata.len() > 1;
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
    if stratified {
        let covariate = summary
            .request
            .stratify
            .as_ref()
            .map(|s| s.covariate.clone())
            .unwrap_or_default();
        // A VPC sets no colour of its own, so neither layout is refused; were one, it is said.
        if let Err(e) = crate::split_by(
            &mut figure,
            "stratum",
            &covariate,
            strata.clone(),
            if overlaid {
                GroupLayout::Overlay
            } else {
                GroupLayout::Panels
            },
            FacetScales::Fixed,
        ) {
            figure.notes.push(e);
        }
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

/// What makes two VPC summaries the same check of two models (issue #380): the request, the
/// observed events, the endpoint and the strata. Each difference is named.
pub fn pair_differences(first: &VpcSummary, second: &VpcSummary) -> Vec<String> {
    let mut out = Vec::new();
    if first.request_digest != second.request_digest {
        out.push(format!(
            "the requests differ ({} and {})",
            first.request_digest, second.request_digest
        ));
    }
    match (
        first.sources.get("events_fingerprint"),
        second.sources.get("events_fingerprint"),
    ) {
        (Some(a), Some(b)) if a == b => {}
        (Some(a), Some(b)) => out.push(format!("the observed events differ ({a} and {b})")),
        _ => out.push("a summary does not record its events' fingerprint".into()),
    }
    if first.endpoint != second.endpoint {
        out.push(format!(
            "the endpoints differ ({} and {})",
            first.endpoint, second.endpoint
        ));
    }
    let names = |s: &VpcSummary| s.strata.iter().map(|s| s.name.clone()).collect::<Vec<_>>();
    if names(first) != names(second) {
        out.push(format!(
            "the strata differ ({} and {})",
            names(first).join(", "),
            names(second).join(", ")
        ));
    }
    out
}

/// One check of two models side by side (issue #380): a column per model and a row per stratum,
/// on shared axes. Refused unless the two summaries are the same check ([`pair_differences`]):
/// the same request, observed events, endpoint and strata. The observed statistics are then the
/// same in both columns, and what differs is each model's simulated intervals.
pub fn vpc_pair_figure(
    first: (&str, &VpcSummary),
    second: (&str, &VpcSummary),
    options: &VpcFigure,
) -> Result<Figure, String> {
    if first.0 == second.0 {
        return Err(format!(
            "the two models need different labels (both are `{}`)",
            first.0
        ));
    }
    let differences = pair_differences(first.1, second.1);
    if !differences.is_empty() {
        return Err(format!(
            "the two summaries are not one check of two models: {}",
            differences.join("; ")
        ));
    }
    let options = VpcFigure {
        layout: GroupLayout::Panels,
        ..options.clone()
    };
    let models = vec![first.0.to_string(), second.0.to_string()];
    let mut figure = vpc_figure(first.1, &options);
    let other = vpc_figure(second.1, &options);
    let tag = |figure: &mut Figure, code: u32| {
        for table in &mut figure.tables {
            let rows = table.rows();
            table.columns.push(Column::category(
                "model",
                models.clone(),
                vec![Some(code); rows],
            ));
        }
    };
    tag(&mut figure, 0);
    let mut other = other;
    tag(&mut other, 1);
    for mut table in other.tables {
        table.id = format!("b.{}", table.id);
        figure.tables.push(table);
    }
    for mut layer in other.layers {
        // A reference line reads no table and is already drawn in every panel.
        if layer.table.is_none() {
            continue;
        }
        layer.id = format!("b.{}", layer.id);
        layer.table = layer.table.map(|t| format!("b.{t}"));
        layer.attached_to = layer.attached_to.map(|l| format!("b.{l}"));
        // The same series as the first model's: one legend entry.
        layer.in_legend = false;
        figure.layers.push(layer);
    }
    let strata: Vec<String> = first.1.strata.iter().map(|s| s.name.clone()).collect();
    let covariate = first
        .1
        .request
        .stratify
        .as_ref()
        .map(|s| s.covariate.clone())
        .unwrap_or_default();
    figure.facet = Some(crate::Facet::Grid {
        rows: (strata.len() > 1).then(|| crate::FacetVariable {
            column: "stratum".into(),
            label: covariate,
            levels: strata,
        }),
        cols: Some(crate::FacetVariable {
            column: "model".into(),
            label: "model".into(),
            levels: models.clone(),
        }),
        scales: FacetScales::Fixed,
        empty: crate::EmptyPanels::Show,
    });
    figure.title = format!("{} · {} vs {}", figure.title, first.0, second.0);
    // Each stratum's support (the same in both columns), and what each model's simulation lacks.
    for (k, stratum) in first.1.strata.iter().enumerate() {
        let mut subjects: Vec<&str> = stratum.points.iter().map(|p| p.subject.as_str()).collect();
        subjects.sort_unstable();
        subjects.dedup();
        let lacking = |s: &mantra_predictive_check::vpc::VpcStratum| {
            let undefined = s
                .bins
                .iter()
                .filter(|b| b.simulated.iter().any(|q| q.median.is_none()))
                .count();
            (s.simulated_absent > 0 || undefined > 0).then(|| {
                format!(
                    "{} absent simulated values, {undefined} of {} {} with an undefined simulated percentile",
                    s.simulated_absent,
                    s.bins.len(),
                    if matches!(first.1.request.binning, Binning::Binless { .. }) {
                        "grid points"
                    } else {
                        "bins"
                    }
                )
            })
        };
        let mut note = format!(
            "{}: {} subjects, {} records",
            stratum.name,
            subjects.len(),
            stratum.points.len()
        );
        for (label, s) in [(first.0, stratum), (second.0, &second.1.strata[k])] {
            if let Some(text) = lacking(s) {
                note.push_str(&format!("; {label}: {text}"));
            }
        }
        figure.notes.push(note);
    }
    for note in other.notes {
        if !figure.notes.contains(&note) {
            figure.notes.push(format!("{}: {note}", second.0));
        }
    }
    let hash = |s: &VpcSummary| {
        s.sources
            .get("model_hash")
            .map(|h| h.chars().take(12).collect::<String>())
            .unwrap_or_default()
    };
    figure.notes.push(format!(
        "one check of two models: the same request, observed events, endpoint and strata; {} is model {}, {} is model {}{}",
        first.0,
        hash(first.1),
        second.0,
        hash(second.1),
        if hash(first.1) == hash(second.1) {
            " (the same model)"
        } else {
            ""
        }
    ));
    figure.notes.push(format!(
        "{}: {} replicates; {}: {} replicates",
        first.0, first.1.replicates, second.0, second.1.replicates
    ));
    Ok(figure)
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
            numbers: None,
        },
    );
    builder::stamp(&mut figure, "vpc_censored_fraction");
    figure.analysis = Some(summary.kind.clone());
    let strata: Vec<String> = summary.strata.iter().map(|s| s.name.clone()).collect();
    let stratified = summary.request.stratify.is_some() && strata.len() > 1;
    let overlaid = stratified && options.layout == GroupLayout::Overlay;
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
    if stratified {
        // A VPC sets no colour of its own, so neither layout is refused; were one, it is said.
        if let Err(e) = crate::split_by(
            &mut figure,
            "stratum",
            &covariate,
            strata,
            if overlaid {
                GroupLayout::Overlay
            } else {
                GroupLayout::Panels
            },
            FacetScales::Fixed,
        ) {
            figure.notes.push(e);
        }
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
    use crate::Facet;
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
                    pred: Some(2.0),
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
                ..Default::default()
            }),
            select: None,
            correction: Correction::None,
            reference_prediction: None,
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
                atoms: &[],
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
                layout: GroupLayout::Overlay,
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

    /// Issue #395: the y axis is linear unless a log axis is asked for, and then on every panel of
    /// a single check and of a matched pair; no value of the tables is changed to fit it.
    #[test]
    fn a_log_y_axis_is_declared_on_the_scale_and_leaves_the_values_as_they_are() {
        let s = summary(true, Some(0.5), false);
        let linear = vpc_figure(&s, &VpcFigure::default());
        assert_eq!(linear.y.transform(), Transform::Linear);
        let log = VpcFigure {
            y_transform: Transform::Log10,
            points: true,
            ..VpcFigure::default()
        };
        let figure = vpc_figure(&s, &log);
        assert_eq!(figure.y.transform(), Transform::Log10);
        assert!(
            figure.problems(&[]).is_empty(),
            "{:?}",
            figure.problems(&[])
        );
        let with_points = vpc_figure(
            &s,
            &VpcFigure {
                points: true,
                ..VpcFigure::default()
            },
        );
        assert_eq!(figure.tables, with_points.tables);
        assert_eq!(figure.notes, with_points.notes);
        let with_events = |mut s: VpcSummary, hash: &str| {
            s.sources
                .insert("events_fingerprint".into(), "sha256:e".into());
            s.sources.insert("model_hash".into(), hash.into());
            s
        };
        let (base, refit) = (
            with_events(summary(true, None, false), "aaaa"),
            with_events(summary(true, None, true), "bbbb"),
        );
        let pair = vpc_pair_figure(("base", &base), ("refit", &refit), &log).unwrap();
        assert_eq!(pair.y.transform(), Transform::Log10);
    }

    #[test]
    fn a_matched_pair_is_a_stratum_by_model_grid_and_anything_else_is_refused_by_name() {
        let with_events = |mut s: VpcSummary, hash: &str| {
            s.sources
                .insert("events_fingerprint".into(), "sha256:e".into());
            s.sources.insert("model_hash".into(), hash.into());
            s
        };
        let base = with_events(summary(true, None, false), "aaaa");
        let refit = with_events(summary(true, None, true), "bbbb");
        let figure =
            vpc_pair_figure(("base", &base), ("refit", &refit), &VpcFigure::default()).unwrap();
        let Some(Facet::Grid { rows, cols, .. }) = &figure.facet else {
            panic!("a grid: {:?}", figure.facet);
        };
        let strata: Vec<String> = base.strata.iter().map(|s| s.name.clone()).collect();
        assert_eq!(rows.as_ref().unwrap().levels, strata);
        assert_eq!(cols.as_ref().unwrap().levels, ["base", "refit"]);
        assert_eq!(figure.panels().len(), 2 * strata.len());
        // Every table is one model's, and the second model's layers repeat no legend entry.
        let single = vpc_figure(&base, &VpcFigure::default());
        assert_eq!(figure.tables.len(), 2 * single.tables.len());
        for table in &figure.tables {
            let model = table.column("model").expect("a model column");
            let expected = if table.id.starts_with("b.") {
                "refit"
            } else {
                "base"
            };
            assert!((0..table.rows()).all(|r| model.values.text_at(r) == Some(expected)));
        }
        assert!(figure
            .layers
            .iter()
            .filter(|l| l.id.starts_with("b."))
            .all(|l| !l.in_legend));
        // The same values as each model's own figure.
        for table in &single.tables {
            let paired = figure.table(&table.id).unwrap();
            for column in &table.columns {
                assert_eq!(paired.column(&column.name), Some(column), "{}", table.id);
            }
        }
        let notes = figure.notes.join("\n");
        assert!(
            notes.contains("WT < 70: 4 subjects, 12 records; refit: 1 absent simulated values"),
            "{notes}"
        );
        assert!(
            notes.contains("base is model aaaa, refit is model bbbb"),
            "{notes}"
        );
        assert!(
            figure.problems(&[]).is_empty(),
            "{:?}",
            figure.problems(&[])
        );

        // Another request, other events, other strata: each named.
        let unstratified = with_events(summary(false, None, false), "cccc");
        let refused = vpc_pair_figure(
            ("base", &base),
            ("refit", &unstratified),
            &VpcFigure::default(),
        )
        .unwrap_err();
        assert!(refused.contains("the requests differ"), "{refused}");
        assert!(refused.contains("the strata differ"), "{refused}");
        let mut elsewhere = refit.clone();
        elsewhere
            .sources
            .insert("events_fingerprint".into(), "sha256:f".into());
        let refused = vpc_pair_figure(
            ("base", &base),
            ("refit", &elsewhere),
            &VpcFigure::default(),
        )
        .unwrap_err();
        assert!(refused.contains("the observed events differ"), "{refused}");
        let unrecorded = summary(true, None, false);
        assert!(vpc_pair_figure(
            ("a", &unrecorded),
            ("b", &unrecorded),
            &VpcFigure::default()
        )
        .unwrap_err()
        .contains("does not record its events' fingerprint"));
        assert!(vpc_pair_figure(("a", &base), ("a", &refit), &VpcFigure::default()).is_err());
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
