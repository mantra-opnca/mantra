//! Derived-metric VPC figures (issue #87, slice 3) from their summaries, one view at a time:
//! nothing is computed, the summaries' statistics are drawn.
//!
//! * `series`: the continuous VPC figure of the derived series.
//! * `incidence`: each cause's observed cumulative incidence as a step function, the replicates'
//!   interval at the declared times as a ribbon and their median dashed, a panel per cause;
//!   strata are rows of panels, or overlaid in colours.
//! * `proportion`: per stratum, the replicates' interval as whiskers, their median and the
//!   observed share as points.
//! * `distribution`: per quantile (panels per stratum), the same.
//! * `comparison` (issue #486): each statistic's replicate values with the observed one, and in a
//!   second figure each subject's percentile among its own simulations (`placement.rs`).

use crate::placement::{self, PercentilePanel, StatisticPanel, Study};
use crate::vpc::VpcFigure;
use crate::vpc_discrete::{category_column, percent, qualification, stamp, stat, unit_scale};
use crate::GroupLayout;
use crate::{
    builder, ColorScale, Column, ColumnRole, DataTable, EmptyPanels, Facet, FacetScales,
    FacetVariable, Figure, Geom, IntervalDefinition, Layer, Mapping, Scale, SeriesRole, StatRecord,
    StepDirection,
};
use mantra_predictive_check::derived::{
    Compared, ComparisonStratum, DerivedMetricVpcSummary, ViewSummary,
};
use mantra_predictive_check::incidence::{Estimator, EventStratum};
use std::collections::BTreeMap;

/// The view of a summary a figure draws: by name, or the first.
pub fn view_index(summary: &DerivedMetricVpcSummary, name: Option<&str>) -> Result<usize, String> {
    match name {
        None => Ok(0),
        Some(name) => summary
            .views
            .iter()
            .position(|v| v.name() == name)
            .ok_or_else(|| {
                format!(
                    "the summary has no view `{name}` (it has {})",
                    summary
                        .views
                        .iter()
                        .map(|v| format!("`{}`", v.name()))
                        .collect::<Vec<_>>()
                        .join(", ")
                )
            }),
    }
}

fn common_notes(figure: &mut Figure, summary: &DerivedMetricVpcSummary, view: &str) {
    // A series view's inner check already states the request's design assumptions (its own
    // summary's note); a figure says each note once.
    let assumptions = format!("design assumptions: {}", summary.request.design_assumptions);
    if !figure.notes.contains(&assumptions) {
        figure.notes.push(assumptions);
    }
    figure.notes.extend(summary.notes.iter().cloned());
    if !summary.other_states.is_empty() {
        figure.notes.push(format!(
            "not visits: {}",
            summary
                .other_states
                .iter()
                .map(|(k, v)| format!("{v} {k}"))
                .collect::<Vec<_>>()
                .join(", ")
        ));
    }
    stamp(
        figure,
        &summary.sources,
        view,
        &summary.request_digest,
        summary.replicates,
    );
}

/// The figure of view `index` of a derived-metric VPC summary.
pub fn derived_figure(
    summary: &DerivedMetricVpcSummary,
    index: usize,
    layout: GroupLayout,
) -> Result<Figure, String> {
    let view = summary
        .views
        .get(index)
        .ok_or_else(|| format!("the summary has no view {index}"))?;
    Ok(match view {
        ViewSummary::Series {
            name,
            unknown_values,
            summary: series,
        } => {
            let mut figure = crate::vpc::vpc_figure(
                series,
                &VpcFigure {
                    x_unit: series.time_unit.clone(),
                    y_unit: None,
                    points: false,
                    layout,
                    ..VpcFigure::default()
                },
            );
            figure.title = format!("Derived-metric VPC · {name}");
            // The series summary is an inner VPC with no sources of its own: the check's
            // provenance and notes are the derived summary's, as for every other view (issue #324).
            common_notes(&mut figure, summary, name);
            if *unknown_values > 0 {
                figure.notes.push(format!(
                    "{unknown_values} observed visits have no known derived value (a censored visit or reference) and are not compared"
                ));
            }
            figure
        }
        ViewSummary::Incidence {
            name,
            estimator,
            causes,
            strata,
        } => {
            let start = summary
                .request
                .views
                .iter()
                .find_map(|v| match v {
                    mantra_predictive_check::derived::View::Incidence {
                        name: n, times, ..
                    } if n == name => Some(times[0]),
                    _ => None,
                })
                .unwrap_or(0.0);
            incidence_figure(summary, name, *estimator, causes, strata, start, layout)
        }
        ViewSummary::Proportion {
            name,
            metric,
            strata,
        } => {
            let rows: Vec<(String, String, &Compared)> = strata
                .iter()
                .map(|s| (s.name.clone(), String::new(), &s.proportion))
                .collect();
            let mut figure = interval_figure(
                summary,
                name,
                &format!("Share of subjects with `{metric}`"),
                "stratum",
                &rows,
                true,
            );
            for s in strata {
                figure.notes.push(format!(
                    "{}: {} held, {} not, {} undecided",
                    s.name, s.held, s.not_held, s.undecided
                ));
            }
            figure
        }
        ViewSummary::Distribution {
            name,
            metric,
            strata,
        } => {
            let mut rows = Vec::new();
            for s in strata {
                for q in &s.quantiles {
                    rows.push((format!("p{}", percent(q.p)), s.name.clone(), &q.value));
                }
            }
            let mut figure = interval_figure(
                summary,
                name,
                &format!("`{metric}` across subjects"),
                "quantile",
                &rows,
                false,
            );
            for s in strata {
                figure.notes.push(format!(
                    "{}: {} subjects with a value, {} without",
                    s.name, s.values, s.without_value
                ));
            }
            figure
        }
        ViewSummary::Comparison {
            name,
            metric,
            strata,
        } => {
            let mut names = Vec::new();
            let mut panels = Vec::new();
            for s in strata {
                for c in &s.statistics {
                    let label = c.statistic.label();
                    names.push(if strata.len() > 1 {
                        format!("{} · {label}", s.name)
                    } else {
                        label.clone()
                    });
                    panels.push(StatisticPanel {
                        label,
                        values: c.replicates.iter().filter_map(|r| r.value).collect(),
                        defined: c.placed.defined_replicates,
                        median: c.placed.median,
                        lower: c.placed.lower,
                        upper: c.placed.upper,
                        observed: c.placed.observed,
                        undefined: c.placed.observed_undefined.clone(),
                        percentile: c.placed.percentile,
                    });
                }
            }
            let mut figure = comparison_base(
                format!("Derived-metric VPC · {name} · statistics across subjects"),
                &format!("Statistic of `{metric}`"),
                "Replicates",
            );
            let study = comparison_study(summary, &names, "statistic");
            if placement::draw_statistics(&mut figure, &study, &panels)? == 0 {
                return Err(format!(
                    "view `{name}`: every statistic is undefined in every replicate: there is nothing to draw"
                ));
            }
            figure.facet = Some(study.facet(FacetScales::Free));
            comparison_notes(&mut figure, strata);
            common_notes(&mut figure, summary, name);
            figure
        }
    })
}

/// Bins of the percentile histogram on `[0, 1]`.
const PERCENTILE_BINS: usize = 10;

/// A comparison view's second figure: each subject's percentile among its own simulated values, a
/// panel per stratum.
pub fn comparison_percentiles_figure(
    summary: &DerivedMetricVpcSummary,
    index: usize,
) -> Result<Figure, String> {
    let view = summary
        .views
        .get(index)
        .ok_or_else(|| format!("the summary has no view {index}"))?;
    let ViewSummary::Comparison {
        name,
        metric,
        strata,
    } = view
    else {
        return Err(format!(
            "view `{}` compares no subject with its own simulations: only a comparison view has \
             percentiles",
            view.name()
        ));
    };
    let names: Vec<String> = strata.iter().map(|s| s.name.clone()).collect();
    let panels: Vec<PercentilePanel> = strata
        .iter()
        .map(|s| PercentilePanel {
            values: s
                .subjects
                .iter()
                .filter_map(|u| u.placed.percentile)
                .collect(),
            tied: s
                .subjects
                .iter()
                .filter(|u| u.placed.tied_replicates > 0)
                .count(),
        })
        .collect();
    let mut figure = comparison_base(
        format!("Derived-metric VPC · {name} · each subject against its simulations"),
        &format!("Percentile of the subject's observed `{metric}` among its simulations"),
        "Density",
    );
    let study = comparison_study(summary, &names, "stratum");
    if placement::draw_percentiles(&mut figure, &study, &panels, PERCENTILE_BINS)? == 0 {
        return Err(format!(
            "view `{name}`: no subject has an observed and simulated value"
        ));
    }
    if strata.len() > 1 {
        figure.facet = Some(study.facet(FacetScales::FreeY));
    }
    comparison_notes(&mut figure, strata);
    common_notes(&mut figure, summary, name);
    Ok(figure)
}

fn comparison_base(title: String, x: &str, y: &str) -> Figure {
    let mut figure = Figure::new(title, Scale::continuous(x), Scale::continuous(y));
    builder::stamp(&mut figure, "derived_metric_vpc");
    figure
}

fn comparison_study<'a>(
    summary: &'a DerivedMetricVpcSummary,
    names: &'a [String],
    label: &'a str,
) -> Study<'a> {
    Study {
        analysis: "derived_metric_vpc",
        column: "panel",
        label,
        names,
        units: "subjects",
        with_value: "subjects with a value",
        interval: summary.request.interval,
        quantile_type: summary.request.quantile_type,
        replicates: summary.replicates,
        request_digest: &summary.request_digest,
        qualification: qualification(summary.simulated_absent),
    }
}

/// Each stratum's denominators on both sides.
fn comparison_notes(figure: &mut Figure, strata: &[ComparisonStratum]) {
    for s in strata {
        let without = |undefined: &BTreeMap<String, usize>| {
            if undefined.is_empty() {
                String::new()
            } else {
                format!(" ({})", crate::nca::reasons(undefined))
            }
        };
        figure.notes.push(format!(
            "{}: {} of {} observed subjects with a value{}; {} of {} simulated subject-replicates{}",
            s.name,
            s.observed_defined,
            s.observed_attempted,
            without(&s.observed_undefined),
            s.simulated_defined,
            s.simulated_attempted,
            without(&s.simulated_undefined),
        ));
    }
}

/// Observed points against the replicates' interval (whiskers) and median, on a discrete x;
/// `rows` are (x level, panel, statistic), panels faceted where there are several.
fn interval_figure(
    summary: &DerivedMetricVpcSummary,
    name: &str,
    y_label: &str,
    x_label: &str,
    rows: &[(String, String, &Compared)],
    unit: bool,
) -> Figure {
    let mut levels: Vec<String> = Vec::new();
    let mut panels: Vec<String> = Vec::new();
    for (x, panel, _) in rows {
        if !levels.contains(x) {
            levels.push(x.clone());
        }
        if !panels.contains(panel) {
            panels.push(panel.clone());
        }
    }
    let mut figure = Figure::new(
        format!("Derived-metric VPC · {name}"),
        Scale::Discrete {
            label: x_label.into(),
            levels: levels.clone(),
        },
        if unit {
            unit_scale(y_label)
        } else {
            Scale::continuous(y_label)
        },
    );
    builder::stamp(&mut figure, "derived_metric_vpc");
    figure.analysis = Some("derived_metric_vpc".into());
    let code = |v: &str, of: &[String]| of.iter().position(|l| l == v).map(|i| i as u32);
    let x: Vec<Option<u32>> = rows.iter().map(|(x, _, _)| code(x, &levels)).collect();
    let panel: Vec<Option<u32>> = rows.iter().map(|(_, p, _)| code(p, &panels)).collect();
    figure.tables.push(
        DataTable::new("statistics")
            .with(category_column("x", &levels, x))
            .with(category_column("panel", &panels, panel))
            .with(Column::number(
                "observed",
                rows.iter().map(|r| r.2.observed).collect(),
            ))
            .with(Column::number(
                "median",
                rows.iter().map(|r| r.2.median).collect(),
            ))
            .with(Column::number(
                "lower",
                rows.iter().map(|r| r.2.lower).collect(),
            ))
            .with(Column::number(
                "upper",
                rows.iter().map(|r| r.2.upper).collect(),
            )),
    );
    let algorithm = format!(
        "each replicate's statistic, then their median and {}% interval (Hyndman-Fan type {})",
        percent(summary.request.interval),
        summary.request.quantile_type.number()
    );
    let mut whiskers = Layer::new(
        "interval",
        "simulated statistic",
        SeriesRole::SimulatedStatistic,
        Geom::ErrorBar,
    );
    whiskers.table = Some("statistics".into());
    whiskers.mapping = Mapping {
        x: Some("x".into()),
        ymin: Some("lower".into()),
        ymax: Some("upper".into()),
        ..Mapping::default()
    };
    whiskers.interval = Some(IntervalDefinition {
        description: format!(
            "{}% interval over {} replicates, their median a point",
            percent(summary.request.interval),
            summary.replicates
        ),
        source: Some("simulation replicates".into()),
        level: Some(summary.request.interval),
        scale: Some(x_label.into()),
        qualification: qualification(summary.simulated_absent),
    });
    whiskers.stat = stat(
        "derived_metric_vpc",
        algorithm.clone(),
        summary.replicates,
        &summary.request_digest,
    );
    let mut median = Layer::new(
        "median",
        "simulated median",
        SeriesRole::SimulatedStatistic,
        Geom::Point,
    );
    median.table = Some("statistics".into());
    median.mapping = Mapping::xy("x", "median");
    median.stat = stat(
        "derived_metric_vpc",
        algorithm,
        summary.replicates,
        &summary.request_digest,
    );
    let mut observed = Layer::new(
        "observed",
        "observed statistic",
        SeriesRole::ObservedStatistic,
        Geom::Point,
    );
    observed.table = Some("statistics".into());
    observed.mapping = Mapping::xy("x", "observed");
    figure.layers.extend([whiskers, median, observed]);
    if panels.len() > 1 {
        figure.facet = Some(Facet::Wrap {
            variables: vec![FacetVariable {
                column: "panel".into(),
                label: summary
                    .request
                    .stratify
                    .as_ref()
                    .map(|s| s.covariate.clone())
                    .unwrap_or_default(),
                levels: panels,
            }],
            columns: 3,
            scales: FacetScales::Fixed,
            empty: EmptyPanels::Show,
        });
    }
    common_notes(&mut figure, summary, name);
    figure
}

/// An incidence view's figure: each cause's cumulative incidence, a panel per cause.
#[allow(clippy::too_many_arguments)]
fn incidence_figure(
    summary: &DerivedMetricVpcSummary,
    name: &str,
    estimator: Estimator,
    causes: &[String],
    strata_summaries: &[EventStratum],
    start: f64,
    layout: GroupLayout,
) -> Figure {
    let causes = &causes.to_vec();
    let mut figure = Figure::new(
        format!("Derived-metric VPC · {name}"),
        Scale::continuous("Time").with_unit(summary.time_unit.clone()),
        unit_scale("Cumulative incidence"),
    );
    builder::stamp(&mut figure, "derived_metric_vpc");
    figure.analysis = Some("derived_metric_vpc".into());
    let strata: Vec<String> = strata_summaries.iter().map(|s| s.name.clone()).collect();
    let stratified = summary.request.stratify.is_some() && strata.len() > 1;
    let overlaid = stratified && layout == GroupLayout::Overlay;
    let fill = overlaid.then(|| "stratum".to_string());
    let (mut t, mut lo, mut med, mut hi, mut sc, mut st, mut sg) = (
        Vec::new(),
        Vec::new(),
        Vec::new(),
        Vec::new(),
        Vec::new(),
        Vec::new(),
        Vec::new(),
    );
    let (mut ct, mut ci, mut cc, mut cst, mut cg) =
        (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new());
    let mut absent = 0usize;
    for (s, stratum) in strata_summaries.iter().enumerate() {
        absent += stratum.simulated.absent;
        for p in &stratum.points {
            for (c, point) in p.causes.iter().enumerate() {
                t.push(p.time);
                lo.push(point.lower);
                med.push(point.median);
                hi.push(point.upper);
                sc.push(Some(c as u32));
                st.push(Some(s as u32));
                sg.push(Some(format!("{}|{}", stratum.name, causes[c])));
            }
        }
        // Each cause's observed step function from zero to its last time.
        let first = stratum
            .observed_curve
            .first()
            .map_or(start, |step| step.time.min(start));
        for (c, cause) in causes.iter().enumerate() {
            let mut push = |time: f64, value: f64| {
                ct.push(time);
                ci.push(Some(value));
                cc.push(Some(c as u32));
                cst.push(Some(s as u32));
                cg.push(Some(format!("{}|{cause}", stratum.name)));
            };
            push(first, 0.0);
            for step in &stratum.observed_curve {
                push(step.time, step.incidence[c]);
            }
            let end = stratum
                .observed_curve
                .last()
                .map_or(0.0, |s| s.incidence[c]);
            push(stratum.observed_last, end);
        }
    }
    figure.tables.push(
        DataTable::new("simulated")
            .with(Column::finite("time", t))
            .with(Column::number("lower", lo))
            .with(Column::number("median", med))
            .with(Column::number("upper", hi))
            .with(category_column("cause", causes, sc))
            .with(category_column("stratum", &strata, st))
            .with(Column::text("group", ColumnRole::Value, sg)),
    );
    figure.tables.push(
        DataTable::new("observed")
            .with(Column::finite("time", ct))
            .with(Column::number("incidence", ci))
            .with(category_column("cause", causes, cc))
            .with(category_column("stratum", &strata, cst))
            .with(Column::text("group", ColumnRole::Value, cg)),
    );
    let estimator_label = match estimator {
        Estimator::KaplanMeier => "1 - Kaplan-Meier",
        Estimator::AalenJohansen => "Aalen-Johansen cumulative incidence",
    };
    let algorithm = format!(
        "each replicate's {estimator_label} of each cause read at the declared times, then their median and {}% interval (Hyndman-Fan type {})",
        percent(summary.request.interval),
        summary.request.quantile_type.number()
    );
    let mut ribbon = Layer::new(
        "interval",
        "simulated incidence",
        SeriesRole::SimulatedStatistic,
        Geom::Ribbon,
    );
    ribbon.table = Some("simulated".into());
    ribbon.mapping = Mapping {
        x: Some("time".into()),
        ymin: Some("lower".into()),
        ymax: Some("upper".into()),
        group: Some("group".into()),
        fill: fill.clone(),
        ..Mapping::default()
    };
    ribbon.interval = Some(IntervalDefinition {
        description: format!(
            "{}% interval of the cumulative incidence ({estimator_label}) over {} replicates, their median dashed",
            percent(summary.request.interval),
            summary.replicates
        ),
        source: Some("simulation replicates".into()),
        level: Some(summary.request.interval),
        scale: Some("cumulative incidence".into()),
        qualification: qualification(absent),
    });
    ribbon.stat = stat(
        "event_vpc",
        algorithm.clone(),
        summary.replicates,
        &summary.request_digest,
    );
    let mut median = Layer::new(
        "median",
        "simulated incidence",
        SeriesRole::SimulatedStatistic,
        Geom::Line,
    );
    median.table = Some("simulated".into());
    median.mapping = Mapping {
        x: Some("time".into()),
        y: Some("median".into()),
        group: Some("group".into()),
        fill: fill.clone(),
        ..Mapping::default()
    };
    median.in_legend = false;
    median.stat = stat(
        "event_vpc",
        algorithm,
        summary.replicates,
        &summary.request_digest,
    );
    let mut observed = Layer::new(
        "observed",
        "observed incidence",
        SeriesRole::ObservedStatistic,
        Geom::Step {
            direction: StepDirection::Hv,
        },
    );
    observed.table = Some("observed".into());
    observed.mapping = Mapping {
        x: Some("time".into()),
        y: Some("incidence".into()),
        group: Some("group".into()),
        fill: fill.clone(),
        ..Mapping::default()
    };
    observed.stat = StatRecord {
        transform: match estimator {
            Estimator::KaplanMeier => "kaplan_meier".into(),
            Estimator::AalenJohansen => "aalen_johansen".into(),
        },
        algorithm: Some(format!(
            "{estimator_label}, events counted before censorings at one time"
        )),
        parameters: BTreeMap::new(),
        source_table: None,
    };
    figure.layers.extend([ribbon, median, observed]);
    let stratum_label = summary
        .request
        .stratify
        .as_ref()
        .map(|s| s.covariate.clone())
        .unwrap_or_default();
    let cause_variable = FacetVariable {
        column: "cause".into(),
        label: "event".into(),
        levels: causes.clone(),
    };
    let stratum_variable = FacetVariable {
        column: "stratum".into(),
        label: stratum_label.clone(),
        levels: strata.clone(),
    };
    figure.facet = match (stratified && !overlaid, causes.len() > 1) {
        (true, true) => Some(Facet::Grid {
            rows: Some(stratum_variable),
            cols: Some(cause_variable),
            scales: FacetScales::Fixed,
            empty: EmptyPanels::Show,
        }),
        (true, false) => Some(Facet::Wrap {
            variables: vec![stratum_variable],
            columns: strata.len().min(3) as u32,
            scales: FacetScales::Fixed,
            empty: EmptyPanels::Show,
        }),
        (false, true) => Some(Facet::Wrap {
            variables: vec![cause_variable],
            columns: causes.len().min(4) as u32,
            scales: FacetScales::Fixed,
            empty: EmptyPanels::Show,
        }),
        (false, false) => None,
    };
    if overlaid {
        figure.fill = Some(ColorScale::Discrete {
            label: stratum_label,
            levels: strata.clone(),
        });
    }
    for stratum in strata_summaries {
        let o = &stratum.observed;
        let mut parts = vec![format!("{} subjects", o.subjects)];
        parts.extend(
            causes
                .iter()
                .zip(&o.events)
                .map(|(c, n)| format!("{n} {c}")),
        );
        parts.push(format!("{} censored", o.censored));
        if o.prevalent > 0 {
            parts.push(format!("{} prevalent", o.prevalent));
        }
        let indeterminate: usize = o.indeterminate.values().sum();
        if indeterminate > 0 {
            parts.push(format!("{indeterminate} indeterminate"));
        }
        figure
            .notes
            .push(format!("{}: {}", stratum.name, parts.join(", ")));
    }
    common_notes(&mut figure, summary, name);
    figure
}
