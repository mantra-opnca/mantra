//! Categorical and Kaplan–Meier VPC figures (issue #87, slice 3) from their summaries: nothing is
//! computed, the summaries' proportions and curves are drawn.
//!
//! * Categorical: a panel per category, the proportion of each bin's records in it: the
//!   replicates' interval as a ribbon, their median dashed, the observed proportion as a line with
//!   points. Strata are rows of panels, or overlaid in colours.
//! * Kaplan–Meier: the observed curve as a step function to its last time, the replicates'
//!   interval at the declared times as a ribbon and their median dashed. Strata are panels, or
//!   overlaid in colours.

use crate::GroupLayout;
use crate::{
    builder, ColorScale, Column, ColumnRole, DataTable, EmptyPanels, Facet, FacetScales,
    FacetVariable, Figure, Geom, IntervalDefinition, Layer, Mapping, Qualification, Scale,
    SeriesRole, StatRecord, StepDirection,
};
use mantra_predictive_check::categorical::{
    CategoricalStatistic, CategoricalVpcSummary, CategoryProportion,
};
use mantra_predictive_check::survival::SurvivalVpcSummary;
use serde_json::json;
use std::collections::BTreeMap;

pub(crate) fn percent(p: f64) -> String {
    let s = format!("{:.1}", p * 100.0);
    s.trim_end_matches(".0").to_string()
}

pub(crate) fn unit_scale(label: &str) -> Scale {
    let mut scale = Scale::continuous(label);
    if let Scale::Continuous { limits, .. } = &mut scale {
        *limits = Some([0.0, 1.0]);
    }
    scale
}

pub(crate) fn qualification(absent: usize) -> Qualification {
    if absent == 0 {
        Qualification::Qualified
    } else {
        Qualification::Unqualified {
            reason: format!(
                "{absent} simulated values absent (failed subject simulations), left out of their replicates"
            ),
        }
    }
}

pub(crate) fn stat(
    transform: &str,
    algorithm: String,
    replicates: usize,
    digest: &str,
) -> StatRecord {
    StatRecord {
        transform: transform.into(),
        algorithm: Some(algorithm),
        parameters: BTreeMap::from([
            ("replicates".to_string(), json!(replicates)),
            ("request_digest".to_string(), json!(digest)),
        ]),
        source_table: None,
    }
}

pub(crate) fn stamp(
    figure: &mut Figure,
    sources: &BTreeMap<String, String>,
    endpoint: &str,
    digest: &str,
    replicates: usize,
) {
    figure.provenance.model_semantic_hash = sources.get("model_hash").cloned();
    figure.provenance.events_fingerprint = sources.get("events_fingerprint").cloned();
    figure.provenance.endpoint = Some(endpoint.into());
    figure.provenance.request_digest = Some(digest.into());
    figure.provenance.objective = Some(format!(
        "{replicates} replicates, seed {}",
        sources.get("simulation_seed").cloned().unwrap_or_default()
    ));
}

pub(crate) fn category_column(name: &str, levels: &[String], codes: Vec<Option<u32>>) -> Column {
    Column::category(name, levels.to_vec(), codes)
}

/// The figure of a state-occupancy VPC summary (issue #405): each state's share of a bin's
/// visits, drawn by the categorical figure's path with the states as its categories, titled and
/// labelled as occupancy, and the comparison named in its notes.
pub fn state_occupancy_figure(
    summary: &mantra_predictive_check::state_occupancy::StateOccupancyVpcSummary,
    layout: GroupLayout,
) -> Figure {
    use mantra_predictive_check::categorical::{
        CategoricalBin, CategoricalBinning, CategoricalStratum, CategoricalVpcRequest, Categories,
        CATEGORICAL_VPC_REQUEST_SCHEMA, CATEGORICAL_VPC_SUMMARY_SCHEMA,
    };
    use mantra_predictive_check::vpc::Binning;
    let request = &summary.request;
    let view = CategoricalVpcSummary {
        schema_version: CATEGORICAL_VPC_SUMMARY_SCHEMA.into(),
        request: CategoricalVpcRequest {
            schema_version: CATEGORICAL_VPC_REQUEST_SCHEMA.into(),
            endpoint: Some(summary.chain.clone()),
            x: request.x,
            binning: match &request.binning {
                Binning::Edges { edges, closed } => CategoricalBinning::Edges {
                    edges: edges.clone(),
                    closed: *closed,
                },
                Binning::EqualCount { bins } => CategoricalBinning::EqualCount { bins: *bins },
                Binning::DistinctX { maximum }
                | Binning::Binless {
                    grid_points: maximum,
                    ..
                } => CategoricalBinning::DistinctX { maximum: *maximum },
            },
            categories: Categories::Levels {
                levels: (0..summary.states.len()).map(|s| s as f64).collect(),
            },
            statistic: CategoricalStatistic::Proportion,
            quantile_type: request.quantile_type,
            interval: request.interval,
            stratify: request.stratify.clone(),
            select: None,
            minimum_records: request.minimum_visits,
            design_assumptions: request.design_assumptions.clone(),
            failure_policy: request.failure_policy,
        },
        request_digest: summary.request_digest.clone(),
        endpoint: summary.chain.clone(),
        time_unit: summary.time_unit.clone(),
        replicates: summary.replicates,
        categories: summary.states.clone(),
        strata: summary
            .strata
            .iter()
            .map(|s| CategoricalStratum {
                name: s.name.clone(),
                bins: s
                    .bins
                    .iter()
                    .map(|b| CategoricalBin {
                        lower: b.lower,
                        upper: b.upper,
                        x: b.x,
                        records: b.visits,
                        observed_counts: Vec::new(),
                        proportions: b
                            .shares
                            .iter()
                            .map(|share| CategoryProportion {
                                category: share.state.clone(),
                                observed: share.decoded,
                                median: share.median,
                                lower: share.lower,
                                upper: share.upper,
                                defined_replicates: share.defined_replicates,
                            })
                            .collect(),
                        simulated_expected: b.simulated_expected,
                        simulated_absent: b.simulated_absent,
                    })
                    .collect(),
                binless: None,
            })
            .collect(),
        excluded: Vec::new(),
        other_states: BTreeMap::new(),
        selection: None,
        notes: summary.notes.clone(),
        sources: summary.sources.clone(),
        frem: None,
    };
    let mut figure = categorical_figure(&view, layout);
    figure.title = format!("State-occupancy VPC · {}", summary.chain);
    figure.y = unit_scale("Share of visits in the state");
    builder::stamp(&mut figure, "state_occupancy_vpc");
    figure.analysis = Some("state_occupancy_vpc".into());
    // The states are inferred, never observed: each side is named for what it is.
    let replicate_side = match summary.request.comparison {
        mantra_predictive_check::state_occupancy::OccupancyComparison::DecodedReplicates => {
            "decoded, each replicate"
        }
        mantra_predictive_check::state_occupancy::OccupancyComparison::DrawnPaths => {
            "drawn, each replicate"
        }
    };
    // Panels are the chain's states, not its endpoint.
    if let Some(mantra_plot_spec::Facet::Wrap { variables, .. }) = &mut figure.facet {
        for variable in variables.iter_mut().filter(|v| v.column == "category") {
            variable.label = "decoded state".into();
        }
    }
    for note in &mut figure.notes {
        *note = note.replace("observed proportion", "decoded share");
    }
    for layer in &mut figure.layers {
        layer.name = layer
            .name
            .replace("observed proportion", "decoded from the data")
            .replace("simulated proportion", replicate_side);
        layer.stat.transform = "state_occupancy_vpc".into();
        if let Some(interval) = &mut layer.interval {
            interval.description = interval
                .description
                .replace("of the proportion", "of the share of visits");
            interval.scale = Some("share of visits".into());
        }
    }
    if !summary.failed_replicate_subjects.is_empty() {
        figure.notes.push(format!(
            "{} replicate subjects have no visits in a replicate (first: replicate {} subject {}, {})",
            summary.failed_replicate_subjects.len(),
            summary.failed_replicate_subjects[0].replicate,
            summary.failed_replicate_subjects[0].subject,
            summary.failed_replicate_subjects[0].reason
        ));
    }
    figure
}

/// The figure of a categorical VPC summary.
pub fn categorical_figure(summary: &CategoricalVpcSummary, layout: GroupLayout) -> Figure {
    let x_label = match summary.request.x {
        mantra_predictive_check::vpc::XVariable::Time => "Time",
        mantra_predictive_check::vpc::XVariable::TimeAfterDose => "Time after dose",
    };
    let mut figure = Figure::new(
        format!("Categorical VPC · {}", summary.endpoint),
        Scale::continuous(x_label).with_unit(summary.time_unit.clone()),
        unit_scale(match summary.request.statistic {
            CategoricalStatistic::Proportion => "Proportion of records",
            CategoricalStatistic::AtLeast => "Proportion of records at or above",
        }),
    );
    builder::stamp(&mut figure, "categorical_vpc");
    figure.analysis = Some("categorical_vpc".into());
    let strata: Vec<String> = summary.strata.iter().map(|s| s.name.clone()).collect();
    let stratified = summary.request.stratify.is_some() && strata.len() > 1;
    let overlaid = stratified && layout == GroupLayout::Overlay;
    let categories = &summary.categories;
    let (mut x, mut lo, mut med, mut hi, mut obs, mut cat, mut st, mut group) = (
        Vec::new(),
        Vec::new(),
        Vec::new(),
        Vec::new(),
        Vec::new(),
        Vec::new(),
        Vec::new(),
        Vec::new(),
    );
    let mut absent = 0usize;
    let mut undefined = 0usize;
    let mut smoothing_notes = Vec::new();
    for (s, stratum) in summary.strata.iter().enumerate() {
        // A binned stratum's bins, or a binless one's grid points: (x, proportions).
        let mut at: Vec<(
            f64,
            &[mantra_predictive_check::categorical::CategoryProportion],
        )> = stratum
            .bins
            .iter()
            .map(|b| (b.x, b.proportions.as_slice()))
            .collect();
        for bin in &stratum.bins {
            absent += bin.simulated_absent;
        }
        if let Some(binless) = &stratum.binless {
            absent += binless.simulated_absent;
            at.extend(
                binless
                    .points
                    .iter()
                    .map(|p| (p.x, p.proportions.as_slice())),
            );
            smoothing_notes.push(smoothing_note(&stratum.name, &binless.smoothing, binless));
        }
        for (bin_x, proportions) in at {
            for (c, p) in proportions.iter().enumerate() {
                x.push(bin_x);
                lo.push(p.lower);
                med.push(p.median);
                hi.push(p.upper);
                obs.push(p.observed);
                if p.observed.is_none() {
                    undefined += 1;
                }
                cat.push(Some(c as u32));
                st.push(Some(s as u32));
                group.push(Some(format!("{}|{}", stratum.name, categories[c])));
            }
        }
    }
    let table = DataTable::new("proportions")
        .with(Column::finite("x", x))
        .with(Column::number("lower", lo))
        .with(Column::number("median", med))
        .with(Column::number("upper", hi))
        .with(Column::number("observed", obs))
        .with(category_column("category", categories, cat))
        .with(category_column("stratum", &strata, st))
        .with(Column::text("group", ColumnRole::Value, group));
    figure.tables.push(table);
    let fill = overlaid.then(|| "stratum".to_string());
    let binless = summary.strata.iter().any(|s| s.binless.is_some());
    let algorithm = format!(
        "each replicate's {}, then their median and {}% interval (Hyndman-Fan type {})",
        if binless {
            "smoothed proportion in the category at each grid point"
        } else {
            "proportion of the bin's records in the category"
        },
        percent(summary.request.interval),
        summary.request.quantile_type.number()
    );
    let mut ribbon = Layer::new(
        "interval",
        "simulated proportion",
        SeriesRole::SimulatedStatistic,
        Geom::Ribbon,
    );
    ribbon.table = Some("proportions".into());
    ribbon.mapping = Mapping {
        x: Some("x".into()),
        ymin: Some("lower".into()),
        ymax: Some("upper".into()),
        group: Some("group".into()),
        fill: fill.clone(),
        ..Mapping::default()
    };
    ribbon.interval = Some(IntervalDefinition {
        description: format!(
            "{}% interval of the proportion over {} replicates, their median dashed",
            percent(summary.request.interval),
            summary.replicates
        ),
        source: Some("simulation replicates".into()),
        level: Some(summary.request.interval),
        scale: Some("proportion".into()),
        qualification: qualification(absent),
    });
    ribbon.stat = stat(
        "categorical_vpc",
        algorithm.clone(),
        summary.replicates,
        &summary.request_digest,
    );
    let mut median = Layer::new(
        "median",
        "simulated proportion",
        SeriesRole::SimulatedStatistic,
        Geom::Line,
    );
    median.table = Some("proportions".into());
    median.mapping = Mapping {
        x: Some("x".into()),
        y: Some("median".into()),
        group: Some("group".into()),
        fill: fill.clone(),
        ..Mapping::default()
    };
    median.in_legend = false;
    median.stat = stat(
        "categorical_vpc",
        algorithm,
        summary.replicates,
        &summary.request_digest,
    );
    let mut observed = Layer::new(
        "observed",
        "observed proportion",
        SeriesRole::ObservedStatistic,
        Geom::Line,
    );
    observed.table = Some("proportions".into());
    observed.mapping = Mapping {
        x: Some("x".into()),
        y: Some("observed".into()),
        group: Some("group".into()),
        fill: fill.clone(),
        ..Mapping::default()
    };
    let mut points = Layer::new(
        "observed_points",
        "observed proportion",
        SeriesRole::ObservedStatistic,
        Geom::Point,
    );
    points.table = Some("proportions".into());
    points.mapping = Mapping {
        fill,
        ..Mapping::xy("x", "observed")
    };
    points.in_legend = false;
    figure.layers.extend([ribbon, median, observed]);
    if !binless {
        figure.layers.push(points);
    }
    let category_variable = FacetVariable {
        column: "category".into(),
        label: summary.endpoint.clone(),
        levels: categories.clone(),
    };
    figure.facet = Some(if stratified && !overlaid {
        Facet::Grid {
            rows: Some(FacetVariable {
                column: "stratum".into(),
                label: summary
                    .request
                    .stratify
                    .as_ref()
                    .map(|s| s.covariate.clone())
                    .unwrap_or_default(),
                levels: strata.clone(),
            }),
            cols: Some(category_variable),
            scales: FacetScales::Fixed,
            empty: EmptyPanels::Show,
        }
    } else {
        Facet::Wrap {
            variables: vec![category_variable],
            columns: categories.len().min(5) as u32,
            scales: FacetScales::Fixed,
            empty: EmptyPanels::Show,
        }
    });
    if overlaid {
        figure.fill = Some(ColorScale::Discrete {
            label: summary
                .request
                .stratify
                .as_ref()
                .map(|s| s.covariate.clone())
                .unwrap_or_default(),
            levels: strata,
        });
    }
    if undefined > 0 {
        figure.notes.push(if binless {
            format!("observed proportion undefined at {undefined} grid-point categories")
        } else {
            format!(
                "observed proportion undefined at {undefined} bin-categories (fewer than {} records)",
                summary.request.minimum_records
            )
        });
    }
    figure.notes.extend(smoothing_notes);
    figure.notes.push(format!(
        "design assumptions: {}",
        summary.request.design_assumptions
    ));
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
    stamp(
        &mut figure,
        &summary.sources,
        &summary.endpoint,
        &summary.request_digest,
        summary.replicates,
    );
    figure
}

/// What smoothed a binless categorical stratum, in a sentence.
fn smoothing_note(
    stratum: &str,
    smoothing: &mantra_predictive_check::categorical::CategoricalSmoothing,
    binless: &mantra_predictive_check::categorical::BinlessCategorical,
) -> String {
    let what = match (smoothing.bandwidth, smoothing.lambda) {
        (Some(h), _) => format!("kernel proportions, Gaussian bandwidth {}", short(h)),
        (_, Some(lambda)) => {
            let chosen = if smoothing.criterion.len() > 1 {
                format!(
                    ", lambda by AIC of {} candidates",
                    smoothing.criterion.len()
                )
            } else {
                String::new()
            };
            format!(
                "penalized multinomial logit, {} cubic P-spline coefficients, lambda {}{chosen}",
                smoothing.coefficients.unwrap_or(0),
                short(lambda)
            )
        }
        _ => smoothing.method.clone(),
    };
    format!("{stratum}: {what} over {} records", binless.records)
}

fn short(v: f64) -> String {
    let s = format!("{v:.4}");
    let s = s.trim_end_matches('0').trim_end_matches('.');
    s.to_string()
}

/// The figure of a Kaplan–Meier VPC summary.
pub fn survival_figure(summary: &SurvivalVpcSummary, layout: GroupLayout) -> Figure {
    let mut figure = Figure::new(
        format!("Kaplan-Meier VPC · {}", summary.endpoint),
        Scale::continuous("Time").with_unit(summary.time_unit.clone()),
        unit_scale("Survival"),
    );
    builder::stamp(&mut figure, "survival_vpc");
    figure.analysis = Some("survival_vpc".into());
    let strata: Vec<String> = summary.strata.iter().map(|s| s.name.clone()).collect();
    let stratified = summary.request.stratify.is_some() && strata.len() > 1;
    let overlaid = stratified && layout == GroupLayout::Overlay;
    let fill = overlaid.then(|| "stratum".to_string());
    let (mut t, mut lo, mut med, mut hi, mut st) =
        (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new());
    let (mut ct, mut cs, mut cst) = (Vec::new(), Vec::new(), Vec::new());
    let mut absent = 0usize;
    for (s, stratum) in summary.strata.iter().enumerate() {
        absent += stratum.simulated_absent;
        for p in &stratum.points {
            t.push(p.time);
            lo.push(p.lower);
            med.push(p.median);
            hi.push(p.upper);
            st.push(Some(s as u32));
        }
        // The observed step function from (0, 1) to its last time.
        ct.push(0.0);
        cs.push(Some(1.0));
        cst.push(Some(s as u32));
        for step in &stratum.observed_curve {
            ct.push(step.time);
            cs.push(Some(step.survival));
            cst.push(Some(s as u32));
        }
        let end = stratum.observed_curve.last().map_or(1.0, |s| s.survival);
        ct.push(stratum.observed_last);
        cs.push(Some(end));
        cst.push(Some(s as u32));
    }
    figure.tables.push(
        DataTable::new("simulated")
            .with(Column::finite("time", t))
            .with(Column::number("lower", lo))
            .with(Column::number("median", med))
            .with(Column::number("upper", hi))
            .with(category_column("stratum", &strata, st)),
    );
    figure.tables.push(
        DataTable::new("observed")
            .with(Column::finite("time", ct))
            .with(Column::number("survival", cs))
            .with(category_column("stratum", &strata, cst)),
    );
    let algorithm = format!(
        "each replicate's Kaplan-Meier curve read at the declared times, then their median and {}% interval (Hyndman-Fan type {})",
        percent(summary.request.interval),
        summary.request.quantile_type.number()
    );
    let mut ribbon = Layer::new(
        "interval",
        "simulated survival",
        SeriesRole::SimulatedStatistic,
        Geom::Ribbon,
    );
    ribbon.table = Some("simulated".into());
    ribbon.mapping = Mapping {
        x: Some("time".into()),
        ymin: Some("lower".into()),
        ymax: Some("upper".into()),
        group: Some("stratum".into()),
        fill: fill.clone(),
        ..Mapping::default()
    };
    ribbon.interval = Some(IntervalDefinition {
        description: format!(
            "{}% interval of the Kaplan-Meier survival over {} replicates, their median dashed",
            percent(summary.request.interval),
            summary.replicates
        ),
        source: Some("simulation replicates".into()),
        level: Some(summary.request.interval),
        scale: Some("survival".into()),
        qualification: qualification(absent),
    });
    ribbon.stat = stat(
        "survival_vpc",
        algorithm.clone(),
        summary.replicates,
        &summary.request_digest,
    );
    let mut median = Layer::new(
        "median",
        "simulated survival",
        SeriesRole::SimulatedStatistic,
        Geom::Line,
    );
    median.table = Some("simulated".into());
    median.mapping = Mapping {
        x: Some("time".into()),
        y: Some("median".into()),
        group: Some("stratum".into()),
        fill: fill.clone(),
        ..Mapping::default()
    };
    median.in_legend = false;
    median.stat = stat(
        "survival_vpc",
        algorithm,
        summary.replicates,
        &summary.request_digest,
    );
    let mut observed = Layer::new(
        "observed",
        "observed Kaplan-Meier",
        SeriesRole::ObservedStatistic,
        Geom::Step {
            direction: StepDirection::Hv,
        },
    );
    observed.table = Some("observed".into());
    observed.mapping = Mapping {
        x: Some("time".into()),
        y: Some("survival".into()),
        group: Some("stratum".into()),
        fill: fill.clone(),
        ..Mapping::default()
    };
    observed.stat = StatRecord {
        transform: "kaplan_meier".into(),
        algorithm: Some(
            "the product-limit estimate, events counted before censorings at one time".into(),
        ),
        parameters: BTreeMap::new(),
        source_table: None,
    };
    figure.layers.extend([ribbon, median, observed]);
    let label = summary
        .request
        .stratify
        .as_ref()
        .map(|s| s.covariate.clone())
        .unwrap_or_default();
    if overlaid {
        figure.fill = Some(ColorScale::Discrete {
            label,
            levels: strata.clone(),
        });
    } else if stratified {
        figure.facet = Some(Facet::Wrap {
            variables: vec![FacetVariable {
                column: "stratum".into(),
                label,
                levels: strata.clone(),
            }],
            columns: strata.len().min(3) as u32,
            scales: FacetScales::Fixed,
            empty: EmptyPanels::Show,
        });
    }
    for stratum in &summary.strata {
        figure.notes.push(format!(
            "{}: {} subjects, {} events, {} censored",
            stratum.name, stratum.subjects, stratum.events, stratum.censored
        ));
    }
    figure.notes.push(format!(
        "design assumptions: {}",
        summary.request.design_assumptions
    ));
    figure.notes.extend(summary.notes.iter().cloned());
    stamp(
        &mut figure,
        &summary.sources,
        &summary.endpoint,
        &summary.request_digest,
        summary.replicates,
    );
    figure
}
