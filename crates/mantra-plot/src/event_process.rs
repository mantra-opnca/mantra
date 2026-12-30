//! The event-process VPC figure (issue #401, `docs/vpc.md`, "Event processes") from its summary:
//! nothing is computed, the summary's curves are drawn. Each curve is a step function to the end of
//! the observed follow-up over the replicates' interval, their median dashed; events known only to
//! an assessment interval give two steps, the bounds of Turnbull's estimate, and no median. A
//! competing cause is a panel of its own; strata are panels, or overlaid in colours.

use crate::vpc_discrete::{category_column, percent, qualification, stamp, stat, unit_scale};
use crate::GroupLayout;
use crate::{
    builder, ColorScale, Column, ColumnRole, DataTable, EmptyPanels, Facet, FacetScales,
    FacetVariable, Figure, Geom, IntervalDefinition, Layer, Mapping, Scale, SeriesRole, StatRecord,
    StepDirection,
};
use mantra_predictive_check::event_process::{
    EventProcessCurve, EventProcessVpcSummary, EventQuantity,
};
use std::collections::BTreeMap;

/// The observed step functions of one curve, each from its start to `last`: one, or the lower and
/// upper bound of Turnbull's estimate.
fn observed_steps(
    curve: &EventProcessCurve,
    quantity: EventQuantity,
    first: f64,
    last: f64,
) -> Vec<Vec<(f64, f64)>> {
    let path = |drops: Vec<(f64, f64)>| {
        let mut path = vec![(first, quantity.start())];
        path.extend(drops);
        let end = path.last().expect("it has a start").1;
        path.push((last.max(path.last().expect("it has a start").0), end));
        path
    };
    if quantity != EventQuantity::EventFreeByAssessment {
        return vec![path(
            curve
                .observed_steps
                .iter()
                .map(|s| (s.time, s.value))
                .collect(),
        )];
    }
    let bound =
        |at: fn(&mantra_predictive_check::event_process::TurnbullInterval) -> Option<f64>| {
            let mut left = 1.0;
            path(
                curve
                    .observed_intervals
                    .iter()
                    .filter_map(|i| {
                        let time = at(i).filter(|t| *t <= last)?;
                        left -= i.mass;
                        Some((time, f64::max(left, 0.0)))
                    })
                    .collect(),
            )
        };
    vec![bound(|i| Some(i.after)), bound(|i| i.by)]
}

/// The figure of an event-process VPC summary.
pub fn event_process_figure(summary: &EventProcessVpcSummary, layout: GroupLayout) -> Figure {
    let quantity = summary.quantity;
    let assessed = quantity == EventQuantity::EventFreeByAssessment;
    let label = quantity.label();
    let mut figure = Figure::new(
        format!("Event-process VPC · {}", summary.endpoint),
        Scale::continuous("Time").with_unit(summary.time_unit.clone()),
        if quantity == EventQuantity::MeanCumulativeCount {
            Scale::continuous(label)
        } else {
            unit_scale(label)
        },
    );
    builder::stamp(&mut figure, "event_process_vpc");
    figure.analysis = Some("event_process_vpc".into());
    let strata: Vec<String> = summary.strata.iter().map(|s| s.name.clone()).collect();
    let causes: Vec<String> = summary
        .strata
        .first()
        .map(|s| s.curves.iter().filter_map(|c| c.cause.clone()).collect())
        .unwrap_or_default();
    let stratified = summary.request.stratify.is_some() && strata.len() > 1;
    let overlaid = stratified && layout == GroupLayout::Overlay;
    let fill = overlaid.then(|| "stratum".to_string());
    let first = summary
        .request
        .times
        .first()
        .copied()
        .unwrap_or(0.0)
        .min(0.0);

    let (mut t, mut lo, mut med, mut hi) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    let (mut sc, mut ss, mut sg) = (Vec::new(), Vec::new(), Vec::new());
    let (mut ot, mut ov) = (Vec::new(), Vec::new());
    let (mut oc, mut os, mut og) = (Vec::new(), Vec::new(), Vec::new());
    let mut absent = 0;
    for (s, stratum) in summary.strata.iter().enumerate() {
        absent += stratum.simulated_absent;
        for (c, curve) in stratum.curves.iter().enumerate() {
            let cause = curve.cause.as_ref().map(|_| c as u32);
            let group = format!("{}|{c}", stratum.name);
            for p in &curve.points {
                t.push(p.time);
                lo.push(p.lower);
                med.push(p.median);
                hi.push(p.upper);
                sc.push(cause);
                ss.push(Some(s as u32));
                sg.push(Some(group.clone()));
            }
            for (bound, path) in observed_steps(curve, quantity, first, stratum.observed_last)
                .into_iter()
                .enumerate()
            {
                for (time, value) in path {
                    ot.push(time);
                    ov.push(Some(value));
                    oc.push(cause);
                    os.push(Some(s as u32));
                    og.push(Some(format!("{group}|{bound}")));
                }
            }
        }
    }
    figure.tables.push(
        DataTable::new("simulated")
            .with(Column::finite("time", t))
            .with(Column::number("lower", lo))
            .with(Column::number("median", med))
            .with(Column::number("upper", hi))
            .with(category_column("cause", &causes, sc))
            .with(category_column("stratum", &strata, ss))
            .with(Column::text("group", ColumnRole::Value, sg)),
    );
    figure.tables.push(
        DataTable::new("observed")
            .with(Column::finite("time", ot))
            .with(Column::number("value", ov))
            .with(category_column("cause", &causes, oc))
            .with(category_column("stratum", &strata, os))
            .with(Column::text("group", ColumnRole::Value, og)),
    );

    let level = percent(summary.request.interval);
    let algorithm = format!(
        "each replicate's {} curve read at the declared times, then their {}{level}% interval \
         (Hyndman-Fan type {})",
        summary.estimator,
        if assessed { "bounds' " } else { "median and " },
        summary.request.quantile_type.number()
    );
    let simulated_stat = stat(
        "event_process_vpc",
        algorithm,
        summary.replicates,
        &summary.request_digest,
    );
    let mut ribbon = Layer::new(
        "interval",
        "simulated",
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
        description: if assessed {
            format!(
                "from the lower end of the {level}% interval of the replicates' lower bounds to \
                 the upper end of that of their upper bounds, over {} replicates",
                summary.replicates
            )
        } else {
            format!(
                "{level}% interval of the {} over {} replicates, their median dashed",
                label.to_lowercase(),
                summary.replicates
            )
        },
        source: Some("simulation replicates".into()),
        level: Some(summary.request.interval),
        scale: Some(label.to_lowercase()),
        qualification: qualification(absent),
    });
    ribbon.stat = simulated_stat.clone();
    figure.layers.push(ribbon);
    if !assessed {
        let mut median = Layer::new(
            "median",
            "simulated",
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
        median.stat = simulated_stat;
        figure.layers.push(median);
    }
    let mut observed = Layer::new(
        "observed",
        if assessed {
            "observed bounds"
        } else {
            "observed"
        },
        SeriesRole::ObservedStatistic,
        Geom::Step {
            direction: StepDirection::Hv,
        },
    );
    observed.table = Some("observed".into());
    observed.mapping = Mapping {
        x: Some("time".into()),
        y: Some("value".into()),
        group: Some("group".into()),
        fill,
        ..Mapping::default()
    };
    observed.stat = StatRecord {
        transform: summary.estimator.clone(),
        algorithm: Some(
            "subjects count at risk from their entry, outside their gaps, to the end of their \
             follow-up"
                .into(),
        ),
        parameters: BTreeMap::new(),
        source_table: None,
    };
    figure.layers.push(observed);

    let stratum_label = summary
        .request
        .stratify
        .as_ref()
        .map(|s| s.covariate.clone())
        .unwrap_or_default();
    let stratum_variable = FacetVariable {
        column: "stratum".into(),
        label: stratum_label.clone(),
        levels: strata.clone(),
    };
    let cause_variable = FacetVariable {
        column: "cause".into(),
        label: "cause".into(),
        levels: causes.clone(),
    };
    let wrap = |variable: FacetVariable| {
        let columns = variable.levels.len().min(3) as u32;
        Some(Facet::Wrap {
            variables: vec![variable],
            columns,
            scales: FacetScales::Fixed,
            empty: EmptyPanels::Show,
        })
    };
    figure.facet = match (stratified && !overlaid, causes.len() > 1) {
        (true, true) => Some(Facet::Grid {
            rows: Some(stratum_variable),
            cols: Some(cause_variable),
            scales: FacetScales::Fixed,
            empty: EmptyPanels::Show,
        }),
        (true, false) => wrap(stratum_variable),
        (false, true) => wrap(cause_variable),
        (false, false) => None,
    };
    if overlaid {
        figure.fill = Some(ColorScale::Discrete {
            label: stratum_label,
            levels: strata,
        });
    }
    for stratum in &summary.strata {
        figure.notes.push(format!(
            "{}: {} subjects, {} events, {} subjects with none",
            stratum.name, stratum.subjects, stratum.events, stratum.event_free_subjects
        ));
    }
    if let Some(law) = summary.simulated_under.as_ref().and_then(|s| s.entry_law) {
        figure
            .notes
            .push(format!("simulated under the entry law {}", law.name()));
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
