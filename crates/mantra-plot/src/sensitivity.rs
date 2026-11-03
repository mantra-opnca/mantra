//! Local sensitivity views (issue #87): a `mantra explore-sensitivity` report
//! (`mantra.local-sensitivity-report/v1alpha1`, issue #65) drawn as it states its numbers. A
//! trajectory target is each parameter's sensitivity of one subject's prediction against time,
//! the parameters in their own colours or a panel each, one line per endpoint; a derived-metric
//! target is a tornado of one subject's metric, the parameters ranked by the size of their
//! sensitivity, a one-at-a-time local sensitivity under the report's own definition (the change
//! across each parameter's declared spread, the elasticity, or the derivative), its statement
//! printed. An undefined entry is counted, never drawn as zero.

use crate::{
    builder, Column, ColumnRole, DataTable, FacetScales, Figure, Geom, GroupLayout, Layer, Mapping,
    ReferenceLine, Scale, SeriesRole,
};
use mantra_engine::output_trace::ValueStatus;
use mantra_explore::{SensitivityDefinition, SensitivityReport};

fn definition_words(report: &SensitivityReport) -> &'static str {
    match report.definition {
        SensitivityDefinition::Absolute => "derivative",
        SensitivityDefinition::Relative => "relative sensitivity",
        SensitivityDefinition::Scaled { .. } => "change across the declared spread",
    }
}

/// The subjects of a report's rows, in first-seen order.
pub fn subjects(report: &SensitivityReport) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    for s in report
        .trajectory_rows
        .iter()
        .map(|r| &r.subject)
        .chain(report.metric_rows.iter().map(|r| &r.subject))
    {
        if !out.contains(s) {
            out.push(s.clone());
        }
    }
    out
}

fn subject_of(report: &SensitivityReport, subject: Option<&str>) -> Result<String, String> {
    let all = subjects(report);
    match subject {
        Some(s) if all.iter().any(|x| x == s) => Ok(s.to_string()),
        Some(s) => Err(format!(
            "the report has no subject `{s}` (subjects: {})",
            all.join(", ")
        )),
        None => all
            .first()
            .cloned()
            .ok_or_else(|| "the report holds no rows".to_string()),
    }
}

fn stamp(figure: &mut Figure, report: &SensitivityReport) {
    figure.notes.push(report.statement.clone());
    figure.notes.push(format!(
        "{:?} source; anchor {}",
        report.source, report.anchor_kind
    ));
    let d = &report.denominators;
    if d.failed > 0 || d.undefined_entries > 0 {
        figure.notes.push(format!(
            "{} of {} rows failed; {} entries undefined by the definition, not drawn",
            d.failed, d.requested, d.undefined_entries
        ));
    }
}

/// Each parameter's sensitivity of `subject`'s prediction (the first subject where none is
/// named) against time: the parameters overlaid in their own colours or a panel each, every
/// endpoint its own line.
pub fn trajectory_figure(
    report: &SensitivityReport,
    subject: Option<&str>,
    layout: GroupLayout,
) -> Result<Figure, String> {
    if report.trajectory_rows.is_empty() {
        return Err(
            "the report's target is derived metrics: draw it as a tornado (`--view tornado`)"
                .into(),
        );
    }
    let subject = subject_of(report, subject)?;
    let mut figure = Figure::new(
        format!("Sensitivity of the prediction (subject {subject})"),
        Scale::continuous("Time"),
        Scale::continuous(definition_words(report)),
    );
    builder::stamp(&mut figure, "trajectory_sensitivity");
    figure.provenance.subject = Some(subject.clone());
    let rows: Vec<_> = report
        .trajectory_rows
        .iter()
        .filter(|r| r.subject == subject)
        .collect();
    let failed = rows.iter().filter(|r| r.status != ValueStatus::Ok).count();
    let (mut t, mut s, mut parameter, mut line) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    let mut undefined = 0usize;
    for r in rows.iter().filter(|r| r.status == ValueStatus::Ok) {
        for (k, name) in report.parameters.iter().enumerate() {
            match r.sensitivities.get(k).copied().flatten() {
                Some(v) => {
                    t.push(r.time);
                    s.push(v);
                    parameter.push(Some(name.clone()));
                    line.push(Some(format!("{name} {}", r.endpoint)));
                }
                None => undefined += 1,
            }
        }
    }
    let several_endpoints = rows
        .iter()
        .any(|r| rows.first().is_some_and(|f| f.endpoint != r.endpoint));
    figure.tables.push(
        DataTable::new("sensitivity")
            .with(Column::finite("time", t))
            .with(Column::finite("sensitivity", s))
            .with(Column::text("parameter", ColumnRole::Value, parameter))
            .with(Column::text("line", ColumnRole::Value, line)),
    );
    let mut l = Layer::new("l0", "sensitivity", SeriesRole::Predicted, Geom::Line);
    l.table = Some("sensitivity".into());
    l.mapping = Mapping {
        group: Some("line".into()),
        ..Mapping::xy("time", "sensitivity")
    };
    figure.layers.push(l);
    figure.push_reference("zero", ReferenceLine::Horizontal { y: 0.0 });
    stamp(&mut figure, report);
    if failed > 0 {
        figure
            .notes
            .push(format!("{failed} of the subject's rows have no value"));
    }
    if undefined > 0 {
        figure.notes.push(format!(
            "{undefined} of the subject's entries are undefined"
        ));
    }
    if several_endpoints {
        figure
            .notes
            .push("each endpoint is its own line in each parameter's colour".into());
    }
    crate::split_by(
        &mut figure,
        "parameter",
        "parameter",
        report.parameters.clone(),
        layout,
        FacetScales::FreeY,
    )?;
    Ok(figure)
}

/// A tornado of `subject`'s `metric` (its value, or with `quantity` `time` its time): per
/// parameter the bar from minus to plus its sensitivity (the change across the declared spread
/// in each direction under a scaled definition, the local slope otherwise), ranked by length.
pub fn tornado_figure(
    report: &SensitivityReport,
    subject: Option<&str>,
    metric: Option<&str>,
    quantity: &str,
) -> Result<Figure, String> {
    if report.metric_rows.is_empty() {
        return Err(
            "the report's target is a trajectory: draw it against time (`--view trajectory`)"
                .into(),
        );
    }
    let subject = subject_of(report, subject)?;
    let candidates: Vec<_> = report
        .metric_rows
        .iter()
        .filter(|r| r.subject == subject && r.quantity == quantity)
        .collect();
    let metrics: Vec<&str> = candidates.iter().map(|r| r.metric.as_str()).collect();
    let row = match metric {
        Some(m) => candidates.iter().find(|r| r.metric == m).ok_or_else(|| {
            format!(
                "subject {subject} has no `{m}` {quantity} (metrics: {})",
                metrics.join(", ")
            )
        })?,
        None => candidates
            .first()
            .ok_or_else(|| format!("subject {subject} has no metric {quantity}"))?,
    };
    if row.status != "ok" {
        return Err(format!(
            "{} of subject {subject} has no sensitivity: {}",
            row.metric,
            row.reason.as_deref().unwrap_or(&row.status)
        ));
    }
    // A bar runs from the change for a step down to the change for a step up: -s to +s.
    let mut items: Vec<(String, f64, f64)> = Vec::new();
    let mut undefined = Vec::new();
    for (k, name) in report.parameters.iter().enumerate() {
        match row.sensitivities.get(k).copied().flatten() {
            Some(v) => items.push((name.clone(), -v, v)),
            None => undefined.push(name.clone()),
        }
    }
    let mut figure = crate::distribution::tornado(
        &format!("{} {} sensitivity (subject {subject})", row.metric, quantity),
        &format!("{} of {} ({quantity})", definition_words(report), row.metric),
        0.0,
        &format!(
            "one-at-a-time local sensitivity: each bar is minus to plus the {} of the parameter, the others at the anchor",
            definition_words(report)
        ),
        &items,
    );
    builder::stamp(&mut figure, "metric_tornado");
    // A bar's ends are the parameter stepped down and up, not a low and a high value.
    let rename = |levels: &mut Vec<String>| {
        for l in levels.iter_mut() {
            if l == "low" {
                *l = "parameter down".into();
            } else if l == "high" {
                *l = "parameter up".into();
            }
        }
    };
    if let Some(crate::ColorScale::Discrete { label, levels }) = &mut figure.fill {
        *label = "step".into();
        rename(levels);
    }
    for table in &mut figure.tables {
        for column in &mut table.columns {
            if column.name == "side" {
                if let crate::ColumnValues::Category { levels, .. } = &mut column.values {
                    rename(levels);
                }
            }
        }
    }
    figure.provenance.subject = Some(subject.clone());
    if let Some(value) = row.value {
        figure.notes.push(format!(
            "{} {quantity} at the anchor: {value:.6}",
            row.metric
        ));
    }
    if !undefined.is_empty() {
        figure.notes.push(format!(
            "undefined by the definition, not drawn: {}",
            undefined.join(", ")
        ));
    }
    let largest_error = row
        .error_estimate
        .iter()
        .flatten()
        .copied()
        .fold(0.0_f64, f64::max);
    if largest_error > 0.0 {
        figure.notes.push(format!(
            "largest central-difference truncation estimate {largest_error:.3e}"
        ));
    }
    stamp(&mut figure, report);
    Ok(figure)
}
