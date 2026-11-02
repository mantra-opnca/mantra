//! Plot-data capabilities (issue #87, slice 2): what a result offers a plot, typed, apart from
//! the artifact it came from. An artifact is resolved into one of these once (an adapter); the
//! builders here read only the capability, so a new kind of result that offers an existing
//! capability is drawn by the existing builders unchanged, and nothing branches on a model field
//! or an endpoint's name.

use crate::{
    builder, Column, ColumnRole, DataTable, EmptyPanels, Facet, FacetScales, FacetVariable, Figure,
    Geom, IntervalDefinition, Layer, Mapping, RecordIdentity, Scale, SeriesData, SeriesRole,
    SourceRef,
};

/// A series of values ordered along x (a trajectory, a profile, a trace), with what each value
/// stands for and the record it comes from.
#[derive(Debug, Clone, PartialEq)]
pub struct OrderedSeries {
    pub name: String,
    pub role: SeriesRole,
    /// The panel the series belongs to (an endpoint, a stratum), where there are several.
    pub panel: Option<String>,
    pub points: Vec<(f64, f64)>,
    pub identity: Vec<RecordIdentity>,
}

/// The axes an ordered-series source is drawn on.
#[derive(Debug, Clone, PartialEq)]
pub struct Axes {
    pub x: Scale,
    pub y: Scale,
}

/// A result that offers ordered series.
pub trait OrderedSeriesSource {
    fn axes(&self) -> Axes;
    fn series(&self) -> Vec<OrderedSeries>;
    /// What the result says about itself that a reader must see (failures, exclusions).
    fn notes(&self) -> Vec<String> {
        Vec::new()
    }
    fn source(&self) -> Option<SourceRef> {
        None
    }
}

/// One estimate of one parameter with its interval and what the interval is.
#[derive(Debug, Clone, PartialEq)]
pub struct QualifiedEstimate {
    pub run: String,
    pub parameter: String,
    pub estimate: f64,
    pub interval: Option<(f64, f64)>,
    pub definition: IntervalDefinition,
}

/// A result that offers estimates with qualified intervals.
pub trait QualifiedEstimateSource {
    fn estimates(&self) -> Vec<QualifiedEstimate>;
    fn source(&self) -> Option<SourceRef> {
        None
    }
}

/// Every ordered series as a line (or marks, for a role drawn as marks), one panel per series
/// panel where any series names one.
pub fn ordered_series(title: &str, source: &dyn OrderedSeriesSource) -> Figure {
    let axes = source.axes();
    let mut figure = Figure::new(title, axes.x, axes.y);
    builder::stamp(&mut figure, "ordered_series");
    let series = source.series();
    let mut panels: Vec<String> = Vec::new();
    for s in &series {
        if let Some(p) = &s.panel {
            if !panels.contains(p) {
                panels.push(p.clone());
            }
        }
    }
    for s in series {
        let geom = if s.role.is_line() || s.role == SeriesRole::Simulated {
            Geom::Line
        } else {
            Geom::Point
        };
        let mut data = SeriesData::new(s.name.clone(), s.role, geom).points(&s.points);
        data.identity = s.identity.clone();
        let rows = data.len();
        let id = figure.push_series(data);
        if !panels.is_empty() {
            let table = figure
                .layer(&id)
                .and_then(|l| l.table.clone())
                .expect("a pushed series has a table");
            let level = s.panel.clone().unwrap_or_default();
            if let Some(t) = figure.tables.iter_mut().find(|t| t.id == table) {
                let code = panels.iter().position(|p| *p == level).map(|i| i as u32);
                t.columns
                    .push(Column::category("panel", panels.clone(), vec![code; rows]));
            }
        }
    }
    if !panels.is_empty() {
        figure.facet = Some(Facet::Wrap {
            variables: vec![FacetVariable {
                column: "panel".into(),
                label: "panel".into(),
                levels: panels,
            }],
            columns: 2,
            scales: FacetScales::FreeY,
            empty: EmptyPanels::Show,
        });
    }
    figure.notes.extend(source.notes());
    figure.provenance.sources.extend(source.source());
    figure
}

/// Estimates with their intervals: one panel per parameter (its own x scale), one row per run.
/// Each run's interval definition and qualification go on its layer, so an unqualified one is
/// drawn and labelled as such.
pub fn estimates(title: &str, source: &dyn QualifiedEstimateSource) -> Figure {
    let all = source.estimates();
    let mut runs: Vec<String> = Vec::new();
    let mut parameters: Vec<String> = Vec::new();
    for e in &all {
        if !runs.contains(&e.run) {
            runs.push(e.run.clone());
        }
        if !parameters.contains(&e.parameter) {
            parameters.push(e.parameter.clone());
        }
    }
    let mut figure = Figure::new(
        title,
        Scale::continuous("estimate"),
        Scale::Discrete {
            label: "run".into(),
            levels: runs.clone(),
        },
    );
    builder::stamp(&mut figure, "estimates");
    for (k, run) in runs.iter().enumerate() {
        let mine: Vec<&QualifiedEstimate> = all.iter().filter(|e| &e.run == run).collect();
        let table = format!("run{k}");
        figure.tables.push(
            DataTable::new(&table)
                .with(Column::text(
                    "parameter",
                    ColumnRole::Value,
                    mine.iter().map(|e| Some(e.parameter.clone())).collect(),
                ))
                .with(Column::category(
                    "run",
                    runs.clone(),
                    vec![Some(k as u32); mine.len()],
                ))
                .with(Column::finite("estimate", mine.iter().map(|e| e.estimate)))
                .with(Column::number(
                    "lower",
                    mine.iter()
                        .map(|e| e.interval.map(|i| i.0).filter(|v| v.is_finite()))
                        .collect(),
                ))
                .with(Column::number(
                    "upper",
                    mine.iter()
                        .map(|e| e.interval.map(|i| i.1).filter(|v| v.is_finite()))
                        .collect(),
                )),
        );
        let mut layer = Layer::new(
            format!("l{k}"),
            run.clone(),
            SeriesRole::Estimate,
            Geom::Point,
        );
        layer.table = Some(table);
        layer.mapping = Mapping {
            x: Some("estimate".into()),
            y: Some("run".into()),
            xmin: Some("lower".into()),
            xmax: Some("upper".into()),
            ..Mapping::default()
        };
        layer.interval = mine.first().map(|e| e.definition.clone());
        figure.layers.push(layer);
        let missing: Vec<&String> = parameters
            .iter()
            .filter(|p| !mine.iter().any(|e| &e.parameter == *p))
            .collect();
        if !missing.is_empty() {
            figure.notes.push(format!(
                "not estimated by {run}: {}",
                missing
                    .iter()
                    .map(|s| s.as_str())
                    .collect::<Vec<_>>()
                    .join(", ")
            ));
        }
    }
    figure.facet = Some(Facet::Wrap {
        variables: vec![FacetVariable {
            column: "parameter".into(),
            label: "parameter".into(),
            levels: parameters,
        }],
        columns: 4,
        scales: FacetScales::FreeX,
        empty: EmptyPanels::Show,
    });
    figure.provenance.sources.extend(source.source());
    figure
}
