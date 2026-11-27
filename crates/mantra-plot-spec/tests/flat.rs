//! The flat view (issue #87): what the terminal draws of each geometry. Rectangles become bars at
//! their centres, a geometry the view cannot draw is said by name, horizontal whiskers keep the
//! row's y, and every reference line is drawn across the data's bounds.

use mantra_plot_spec::v1alpha1::{Marker, PlotKind, Point};
use mantra_plot_spec::*;

fn points(series: &v1alpha1::Series) -> Vec<(f64, f64)> {
    series.points.iter().map(|p| (p.x, p.y)).collect()
}

fn pairs(points: &[Point]) -> Vec<(f64, f64)> {
    points.iter().map(|p| (p.x, p.y)).collect()
}

/// A figure of three rows: x 1..3, y 2, 4, 3, an interval on x with one row lacking both ends.
fn figure() -> Figure {
    let mut figure = Figure::new("f", Scale::continuous("x"), Scale::continuous("y"));
    figure.tables.push(
        DataTable::new("t")
            .with(Column::finite("x", [1.0, 2.0, 3.0]))
            .with(Column::finite("y", [2.0, 4.0, 3.0]))
            .with(Column::number("lo", vec![Some(0.5), None, Some(2.5)]))
            .with(Column::number("hi", vec![Some(1.5), None, Some(3.5)]))
            .with(Column::finite("xmin", [0.0, 1.0, 2.0]))
            .with(Column::finite("xmax", [1.0, 2.0, 3.0]))
            .with(Column::finite("zero", [0.0, 0.0, 0.0]))
            .with(Column::text(
                "label",
                ColumnRole::Label,
                vec![Some("a".into()), Some("b".into()), Some("c".into())],
            )),
    );
    figure
}

fn layer(id: &str, geom: Geom, mapping: Mapping) -> Layer {
    let mut layer = Layer::new(id, id, SeriesRole::Estimate, geom);
    layer.table = Some("t".into());
    layer.mapping = mapping;
    layer
}

#[test]
fn horizontal_whiskers_keep_each_rows_y_and_skip_a_row_without_ends() {
    let mut f = figure();
    let mut l = layer(
        "est",
        Geom::Point,
        Mapping {
            xmin: Some("lo".into()),
            xmax: Some("hi".into()),
            ..Mapping::xy("x", "y")
        },
    );
    l.interval = Some(IntervalDefinition::described("90% interval"));
    f.layers.push(l);
    assert!(f.problems(&[]).is_empty(), "{:?}", f.problems(&[]));
    let flat = f.flatten(&PanelKey::default());
    assert_eq!(flat.kind, PlotKind::Scatter);
    let s = &flat.series[0];
    assert_eq!(points(s), [(1.0, 2.0), (2.0, 4.0), (3.0, 3.0)]);
    let band = s.uncertainty.as_ref().unwrap();
    assert_eq!(band.definition, "90% interval");
    assert_eq!(pairs(&band.lower), [(0.5, 2.0), (2.5, 3.0)]);
    assert_eq!(pairs(&band.upper), [(1.5, 2.0), (3.5, 3.0)]);

    // Vertical whiskers at the row's x.
    let mut f = figure();
    let mut l = layer(
        "est",
        Geom::Point,
        Mapping {
            ymin: Some("lo".into()),
            ymax: Some("hi".into()),
            ..Mapping::xy("x", "y")
        },
    );
    l.interval = Some(IntervalDefinition::described("band"));
    f.layers.push(l);
    let band = f.flatten(&PanelKey::default()).series[0]
        .uncertainty
        .clone()
        .unwrap();
    assert_eq!(pairs(&band.lower), [(1.0, 0.5), (3.0, 2.5)]);
    assert_eq!(pairs(&band.upper), [(1.0, 1.5), (3.0, 3.5)]);
}

#[test]
fn error_bars_are_whiskers_without_points_and_rectangles_bars_at_their_centres() {
    let mut f = figure();
    let mut bars = layer(
        "whiskers",
        Geom::ErrorBar,
        Mapping {
            x: Some("x".into()),
            ymin: Some("lo".into()),
            ymax: Some("hi".into()),
            ..Mapping::default()
        },
    );
    bars.interval = Some(IntervalDefinition::described("whiskers"));
    f.layers.push(bars);
    f.layers.push(layer(
        "bins",
        Geom::Rect,
        Mapping {
            xmin: Some("xmin".into()),
            xmax: Some("xmax".into()),
            ymin: Some("zero".into()),
            ymax: Some("y".into()),
            ..Mapping::default()
        },
    ));
    assert!(f.problems(&[]).is_empty(), "{:?}", f.problems(&[]));
    let flat = f.flatten(&PanelKey::default());
    let whiskers = &flat.series[0];
    assert!(whiskers.points.is_empty());
    assert_eq!(whiskers.marker, Marker::Point);
    let band = whiskers.uncertainty.as_ref().unwrap();
    assert_eq!(pairs(&band.lower), [(1.0, 0.5), (3.0, 2.5)]);
    let bins = &flat.series[1];
    assert_eq!(bins.marker, Marker::Bar);
    assert_eq!(points(bins), [(0.5, 2.0), (1.5, 4.0), (2.5, 3.0)]);
    assert_eq!(
        flat.notes,
        ["bins: rectangles drawn as bars at their centres in this view"]
    );
}

#[test]
fn a_geometry_the_view_cannot_draw_is_said_by_name() {
    let mut f = figure();
    f.layers
        .push(layer("dots", Geom::Point, Mapping::xy("x", "y")));
    f.layers.push(layer(
        "arrows",
        Geom::Segment,
        Mapping {
            xend: Some("xmax".into()),
            yend: Some("y".into()),
            ..Mapping::xy("x", "y")
        },
    ));
    f.layers.push(layer(
        "names",
        Geom::Text,
        Mapping {
            label: Some("label".into()),
            ..Mapping::xy("x", "y")
        },
    ));
    f.layers
        .push(layer("shape", Geom::Polygon, Mapping::xy("x", "y")));
    assert!(f.problems(&[]).is_empty(), "{:?}", f.problems(&[]));
    let flat = f.flatten(&PanelKey::default());
    assert_eq!(flat.series.len(), 1);
    assert_eq!(
        flat.notes,
        [
            "arrows: a segment layer is not drawn in this view",
            "names: a text layer is not drawn in this view",
            "shape: a polygon layer is not drawn in this view",
        ]
    );
}

#[test]
fn every_reference_line_spans_the_datas_bounds() {
    let mut f = figure();
    f.layers
        .push(layer("dots", Geom::Point, Mapping::xy("x", "y")));
    for (name, line) in [
        ("h", ReferenceLine::Horizontal { y: 3.5 }),
        ("v", ReferenceLine::Vertical { x: 2.5 }),
        ("identity", ReferenceLine::Identity),
        ("band", ReferenceLine::VerticalBand { from: 1.5, to: 2.5 }),
        (
            "line",
            ReferenceLine::Line {
                intercept: 1.0,
                slope: 0.5,
            },
        ),
    ] {
        f.push_reference(name, line);
    }
    assert!(f.problems(&[]).is_empty(), "{:?}", f.problems(&[]));
    let flat = f.flatten(&PanelKey::default());
    // x spans [1, 3] and y [2, 4].
    let by_name = |n: &str| points(flat.series.iter().find(|s| s.name == n).unwrap());
    assert_eq!(by_name("h"), [(1.0, 3.5), (3.0, 3.5)]);
    assert_eq!(by_name("v"), [(2.5, 2.0), (2.5, 4.0)]);
    assert_eq!(by_name("identity"), [(2.0, 2.0), (3.0, 3.0)]);
    assert_eq!(
        by_name("band"),
        [(1.5, 2.0), (1.5, 4.0), (2.5, 4.0), (2.5, 2.0), (1.5, 2.0)]
    );
    assert_eq!(by_name("line"), [(1.0, 1.5), (3.0, 2.5)]);
    assert!(flat
        .series
        .iter()
        .filter(|s| s.name != "dots")
        .all(|s| s.marker == Marker::Line));

    // With no data there are no bounds, and no reference is drawn.
    let mut empty = Figure::new("e", Scale::continuous("x"), Scale::continuous("y"));
    empty.push_reference("h", ReferenceLine::Horizontal { y: 1.0 });
    assert!(empty.flatten(&PanelKey::default()).series.is_empty());
}

#[test]
fn a_bar_layer_makes_a_bar_chart_and_lines_alone_a_line_chart() {
    let mut f = figure();
    f.layers.push(layer(
        "bars",
        Geom::Bar {
            baseline: 0.0,
            width: None,
        },
        Mapping::xy("x", "y"),
    ));
    assert_eq!(f.flatten(&PanelKey::default()).kind, PlotKind::Bar);
    let mut f = figure();
    f.layers
        .push(layer("curve", Geom::Line, Mapping::xy("x", "y")));
    f.push_reference("h", ReferenceLine::Horizontal { y: 3.0 });
    assert_eq!(f.flatten(&PanelKey::default()).kind, PlotKind::Line);
}

#[test]
fn a_declared_aspect_is_said_not_kept_in_the_flat_view() {
    let mut f = figure();
    assert!(!f
        .flatten(&PanelKey::default())
        .notes
        .iter()
        .any(|n| n.contains("aspect")));
    f.aspect = Some(Aspect::Equal);
    let notes = f.flatten(&PanelKey::default()).notes;
    assert!(
        notes.contains(
            &"the `equal` aspect is not kept in this view; render it as SVG or PNG".to_string()
        ),
        "{notes:?}"
    );
}
