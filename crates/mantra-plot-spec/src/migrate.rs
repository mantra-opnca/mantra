//! `v1alpha1 → v1alpha2`, without loss: every series becomes a table and a layer, every band an
//! interval whose definition keeps the old words (its qualification `not_stated`, since v1alpha1
//! never said), and a timeline's lanes a discrete y scale.

use crate::v1alpha1::{self, AxisScale, Marker, PlotKind, PlotSpec};
use crate::{
    Column, DataTable, Figure, Geom, IntervalDefinition, Layer, Mapping, Positions, Provenance,
    Scale, SeriesData, SeriesInterval, Transform,
};

fn scale_of(axis: &v1alpha1::Axis) -> Scale {
    Scale::Continuous {
        reverse: false,
        label: axis.label.clone(),
        unit: axis.unit.clone(),
        transform: match axis.scale {
            AxisScale::Linear => Transform::Linear,
            AxisScale::Log10 => Transform::Log10,
        },
        limits: None,
        breaks: None,
        numbers: None,
    }
}

fn geom_of(marker: Marker) -> Geom {
    match marker {
        Marker::Point => Geom::Point,
        Marker::Line => Geom::Line,
        Marker::Tick => Geom::Tick,
        Marker::Bar => Geom::Bar {
            baseline: 0.0,
            width: None,
        },
    }
}

fn kind_name(kind: PlotKind) -> &'static str {
    match kind {
        PlotKind::Scatter => "scatter",
        PlotKind::Line => "line",
        PlotKind::Timeline => "timeline",
        PlotKind::Spectrum => "spectrum",
        PlotKind::Bar => "bar",
    }
}

fn finite(values: impl Iterator<Item = f64>) -> Vec<Option<f64>> {
    values.map(|v| v.is_finite().then_some(v)).collect()
}

pub fn from_v1alpha1(spec: &PlotSpec) -> Figure {
    let timeline = spec.kind == PlotKind::Timeline;
    let y = if timeline {
        Scale::Discrete {
            label: spec.y.label.clone(),
            levels: spec.series.iter().map(|s| s.name.clone()).collect(),
        }
    } else {
        scale_of(&spec.y)
    };
    let mut figure = Figure::new(spec.title.clone(), scale_of(&spec.x), y);
    figure.analysis = Some(kind_name(spec.kind).to_string());
    figure.notes = spec.notes.clone();
    figure.provenance = Provenance {
        model_semantic_hash: spec.provenance.model_semantic_hash.clone(),
        events_fingerprint: spec.provenance.events_fingerprint.clone(),
        bundle_id: spec.provenance.bundle_id.clone(),
        run_id: spec.provenance.run_id.clone(),
        subject: spec.provenance.subject.clone(),
        ..Provenance::default()
    };
    for series in &spec.series {
        let mut data = SeriesData::new(series.name.clone(), series.role, geom_of(series.marker));
        data.x = Positions::finite(series.points.iter().map(|p| p.x));
        data.y = if timeline {
            Positions::Levels(vec![series.name.clone(); series.points.len()])
        } else {
            Positions::finite(series.points.iter().map(|p| p.y))
        };
        data.labels = series.labels.clone();
        let mut detached = None;
        if let Some(band) = &series.uncertainty {
            let paired =
                band.lower.len() == series.points.len() && band.upper.len() == series.points.len();
            if paired {
                data.interval = Some(SeriesInterval {
                    definition: IntervalDefinition::described(band.definition.clone()),
                    xmin: Some(finite(band.lower.iter().map(|p| p.x))),
                    xmax: Some(finite(band.upper.iter().map(|p| p.x))),
                    ymin: Some(finite(band.lower.iter().map(|p| p.y))),
                    ymax: Some(finite(band.upper.iter().map(|p| p.y))),
                });
            } else {
                detached = Some(band);
            }
        }
        let parent = figure.push_series(data);
        if let Some(band) = detached {
            // Whiskers that cannot be paired with points row by row are their own layer,
            // attached to the series they belong to.
            let n = figure.layers.len();
            let table_id = format!("t{n}");
            let rows = band.lower.len().min(band.upper.len());
            figure.tables.push(
                DataTable::new(&table_id)
                    .with(Column::number(
                        "xmin",
                        finite(band.lower[..rows].iter().map(|p| p.x)),
                    ))
                    .with(Column::number(
                        "xmax",
                        finite(band.upper[..rows].iter().map(|p| p.x)),
                    ))
                    .with(Column::number(
                        "ymin",
                        finite(band.lower[..rows].iter().map(|p| p.y)),
                    ))
                    .with(Column::number(
                        "ymax",
                        finite(band.upper[..rows].iter().map(|p| p.y)),
                    )),
            );
            let mut layer = Layer::new(
                format!("l{n}"),
                series.name.clone(),
                series.role,
                Geom::ErrorBar,
            );
            layer.table = Some(table_id);
            layer.mapping = Mapping {
                xmin: Some("xmin".into()),
                xmax: Some("xmax".into()),
                ymin: Some("ymin".into()),
                ymax: Some("ymax".into()),
                ..Mapping::default()
            };
            layer.interval = Some(IntervalDefinition::described(band.definition.clone()));
            layer.in_legend = false;
            layer.attached_to = Some(parent);
            figure.layers.push(layer);
        }
    }
    figure
}
