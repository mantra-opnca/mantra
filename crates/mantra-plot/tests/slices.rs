//! Exploration slices (issue #87) from the frozen exploration bundle
//! (`validation/plotting/fixtures/cl_held.bundle`): a held curve, a profile with its confidence
//! set and every point state apart, a tiled surface over two coordinates, and the designs a slice
//! cannot draw refused by name.

use mantra_explore::{ExplorationReport, PointRecord};
use mantra_plot::slices::exploration_slice;
use mantra_plot::{ColorScale, Geom, ReferenceLine, SeriesRole};
use serde_json::{json, Value};
use std::path::Path;

fn bundle(name: &str) -> Vec<u8> {
    std::fs::read(
        Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../validation/plotting/fixtures/cl_held.bundle")
            .join(name),
    )
    .unwrap()
}

fn report() -> Value {
    serde_json::from_slice(&bundle("report.json")).unwrap()
}

/// The point records, the stream header left out.
fn points() -> Vec<Value> {
    String::from_utf8(bundle("points.ndjson"))
        .unwrap()
        .lines()
        .map(|l| serde_json::from_str::<Value>(l).unwrap())
        .filter(|v| v.get("stream_header").is_none())
        .collect()
}

fn typed(report: Value, points: &[Value]) -> (ExplorationReport, Vec<PointRecord>) {
    (
        serde_json::from_value(report).unwrap(),
        points
            .iter()
            .map(|p| serde_json::from_value(p.clone()).unwrap())
            .collect(),
    )
}

fn numbers(figure: &mantra_plot::Figure, table: &str, column: &str) -> Vec<f64> {
    let c = figure.table(table).unwrap().column(column).unwrap();
    (0..c.values.len())
        .map(|r| c.values.number_at(r).unwrap())
        .collect()
}

#[test]
fn a_held_slice_is_the_curve_through_every_evaluated_point_in_axis_order() {
    let raw = points();
    let mut shuffled = raw.clone();
    shuffled.reverse();
    let (report, points) = typed(report(), &shuffled);
    let figure = exploration_slice(&report, &points).unwrap();
    assert!(
        figure.problems(&[]).is_empty(),
        "{:?}",
        figure.problems(&[])
    );
    assert_eq!(
        figure.title,
        "Slice of the laplace continuous observed nll along log_CL"
    );
    assert_eq!(figure.x.label(), "log_CL (log_positive)");
    let x = numbers(&figure, "points", "x");
    let y = numbers(&figure, "points", "y");
    let expected_x: Vec<f64> = raw
        .iter()
        .map(|p| p["axis_values"][0].as_f64().unwrap())
        .collect();
    let expected_y: Vec<f64> = raw.iter().map(|p| p["value"].as_f64().unwrap()).collect();
    assert_eq!(x, expected_x);
    assert_eq!(y, expected_y);
    assert_eq!(
        figure
            .layers
            .iter()
            .map(|l| l.name.as_str())
            .collect::<Vec<_>>(),
        ["laplace continuous observed nll", "evaluated", "anchor"]
    );
    assert!(figure.notes.iter().any(
        |n| n == "13 of 13 points evaluated (0 failed, 0 profiles not converged, 0 at a bound)"
    ));
    assert!(figure
        .notes
        .iter()
        .any(|n| n.starts_with("held_at_anchor nuisance coordinates; ")));
}

#[test]
fn a_profile_draws_each_point_state_apart_its_confidence_set_and_names_its_failures() {
    let mut raw = report();
    raw["nuisance_treatment"] = json!("profiled");
    raw["denominators"]["successful"] = json!(10);
    raw["denominators"]["failed"] = json!(1);
    raw["denominators"]["profile_not_converged"] = json!(1);
    raw["denominators"]["profile_at_bound"] = json!(1);
    raw["summaries"] = json!([{
        "kind": "profile_confidence_set", "evaluand": "population_nll", "level": 0.95,
        "calibration": "chi_square", "degrees_of_freedom": 1, "threshold": 1.920729,
        "reference_minimum": -22.5, "reference_minimum_source": "grid", "points_in_set": 6,
        "points_evaluated": 12, "lower_crossing": 1.2, "upper_crossing": null,
        "range_ended_before_lower_crossing": false, "range_ended_before_upper_crossing": true
    }]);
    let mut pts = points();
    pts[2]["status"] = json!("profile_not_converged");
    pts[5]["status"] = json!("profile_at_bound");
    pts[7]["status"] = json!("evaluation_failed");
    pts[7]["value"] = Value::Null;
    pts[7]["failure"] = json!("mode search failed");
    let (report, points) = typed(raw, &pts);
    let figure = exploration_slice(&report, &points).unwrap();
    assert!(
        figure.problems(&[]).is_empty(),
        "{:?}",
        figure.problems(&[])
    );
    assert_eq!(
        figure.title,
        "Profile of the laplace continuous observed nll along log_CL"
    );
    // Twelve drawn, the failed one only counted.
    assert_eq!(numbers(&figure, "points", "x").len(), 12);
    let states: Vec<(&str, SeriesRole, usize)> = figure
        .layers
        .iter()
        .filter(|l| l.geom == Geom::Point)
        .map(|l| {
            let rows = figure.table(l.table.as_deref().unwrap()).unwrap().rows();
            (l.name.as_str(), l.role, rows)
        })
        .collect();
    assert_eq!(
        states,
        [
            ("evaluated", SeriesRole::Observed, 10),
            ("profile not converged", SeriesRole::Failed, 1),
            ("profile at a bound", SeriesRole::Censored, 1),
        ]
    );
    let set = figure
        .layers
        .iter()
        .find(|l| l.name == "95% profile set")
        .unwrap();
    assert!(matches!(
        set.geom,
        Geom::Reference { line: ReferenceLine::Horizontal { y } } if (y - (-22.5 + 1.920729)).abs() < 1e-12
    ));
    assert!(figure.notes.iter().any(|n| n
        == "95% profile set (chi_square): the minimum -22.5000 plus 1.9207; crossings 1.2000 and beyond the grid"));
    assert!(figure
        .notes
        .iter()
        .any(|n| n == "not drawn: point 7: mode search failed"));
    assert!(figure.notes.iter().any(
        |n| n == "10 of 13 points evaluated (1 failed, 1 profiles not converged, 1 at a bound)"
    ));
}

#[test]
fn two_coordinates_are_a_surface_of_cells_around_each_grid_point() {
    let mut raw = report();
    let a = raw["axes"][0].clone();
    let b = json!({
        "coordinate": "log_V", "coordinate_index": 1, "chart": "log_positive",
        "anchor_value": 3.0, "min": 2.0, "max": 4.0, "values": [2.0, 3.0, 4.0]
    });
    let mut a = a;
    a["values"] = json!([1.0, 1.5, 2.5]);
    a["anchor_value"] = json!(1.5);
    raw["axes"] = json!([a, b]);
    let template = points()[0].clone();
    let mut pts = Vec::new();
    for i in 0..3 {
        for j in 0..3 {
            let mut p = template.clone();
            p["point_id"] = json!(i * 3 + j);
            p["grid_index"] = json!([i, j]);
            let (x, y) = ([1.0, 1.5, 2.5][i], [2.0, 3.0, 4.0][j]);
            p["axis_values"] = json!([x, y]);
            p["value"] = json!((i * 3 + j) as f64);
            pts.push(p);
        }
    }
    pts[4]["status"] = json!("evaluation_failed");
    pts[4]["value"] = Value::Null;
    let (report, points) = typed(raw, &pts);
    let figure = exploration_slice(&report, &points).unwrap();
    assert!(
        figure.problems(&[]).is_empty(),
        "{:?}",
        figure.problems(&[])
    );
    assert_eq!(
        figure.title,
        "The laplace continuous observed nll over log_CL and log_V"
    );
    assert_eq!(figure.layers[0].geom, Geom::Rect);
    // Eight cells: the failed centre is not a cell, and is named.
    assert_eq!(
        numbers(&figure, "cells", "value"),
        [0.0, 1.0, 2.0, 3.0, 5.0, 6.0, 7.0, 8.0]
    );
    // Each cell reaches halfway to its neighbours, as far again at the grid's edge.
    assert_eq!(&numbers(&figure, "cells", "xmin")[..3], [0.75, 0.75, 0.75]);
    assert_eq!(&numbers(&figure, "cells", "xmax")[..3], [1.25, 1.25, 1.25]);
    assert_eq!(numbers(&figure, "cells", "xmin")[4], 1.25);
    assert_eq!(numbers(&figure, "cells", "xmax")[7], 3.0);
    assert_eq!(&numbers(&figure, "cells", "ymin")[..3], [1.5, 2.5, 3.5]);
    assert_eq!(&numbers(&figure, "cells", "ymax")[..3], [2.5, 3.5, 4.5]);
    assert!(
        matches!(&figure.fill, Some(ColorScale::Continuous { label, .. }) if label == "laplace continuous observed nll")
    );
    let anchors: Vec<&ReferenceLine> = figure
        .layers
        .iter()
        .filter_map(|l| match &l.geom {
            Geom::Reference { line } => Some(line),
            _ => None,
        })
        .collect();
    assert_eq!(
        anchors,
        [
            &ReferenceLine::Vertical { x: 1.5 },
            &ReferenceLine::Horizontal { y: 3.0 }
        ]
    );
    assert!(figure
        .notes
        .iter()
        .any(|n| n == "not drawn: point 4: no value"));
}

#[test]
fn a_design_a_slice_cannot_draw_is_refused_by_name() {
    let mut raw = report();
    raw["design"] = json!("sobol:64");
    let (report, points) = typed(raw, &points());
    assert_eq!(
        exploration_slice(&report, &points).unwrap_err(),
        "a `sobol:64` design has no slice to draw: a slice is a tensor grid over one or two coordinates"
    );
    let mut raw = self::report();
    let axis = raw["axes"][0].clone();
    raw["axes"] = json!([axis.clone(), axis.clone(), axis]);
    let (report, points) = typed(raw, &self::points());
    assert_eq!(
        exploration_slice(&report, &points).unwrap_err(),
        "a slice is over one or two coordinates; this exploration scanned 3"
    );
}

/// The 3 x 3 surface of `two_coordinates_are_a_surface_of_cells_around_each_grid_point`, its
/// centre failed where `fail` says so.
fn surface(fail: bool) -> (ExplorationReport, Vec<PointRecord>) {
    let mut raw = report();
    let mut a = raw["axes"][0].clone();
    let b = json!({
        "coordinate": "log_V", "coordinate_index": 1, "chart": "log_positive",
        "anchor_value": 3.0, "min": 2.0, "max": 4.0, "values": [2.0, 3.0, 4.0]
    });
    a["values"] = json!([1.0, 1.5, 2.5]);
    a["anchor_value"] = json!(1.5);
    raw["axes"] = json!([a, b]);
    let template = points()[0].clone();
    let mut pts = Vec::new();
    for i in 0..3 {
        for j in 0..3 {
            let mut p = template.clone();
            p["point_id"] = json!(i * 3 + j);
            p["grid_index"] = json!([i, j]);
            let (x, y) = ([1.0, 1.5, 2.5][i], [2.0, 3.0, 4.0][j]);
            p["axis_values"] = json!([x, y]);
            p["value"] = json!((x - 1.5f64).powi(2) + (y - 3.0f64).powi(2));
            pts.push(p);
        }
    }
    if fail {
        pts[4]["status"] = json!("evaluation_failed");
        pts[4]["value"] = Value::Null;
    }
    typed(raw, &pts)
}

#[test]
fn a_surface_has_contour_views_beside_its_unchanged_tiles() {
    use mantra_plot::contour::{ContourRequest, MissingPolicy, SurfaceView};
    use mantra_plot::slices::exploration_surface;
    let (report, points) = surface(false);
    let request = ContourRequest::default();
    let tiles = exploration_slice(&report, &points).unwrap();
    assert_eq!(
        exploration_surface(&report, &points, SurfaceView::Tiles, &request)
            .unwrap()
            .digest(),
        tiles.digest()
    );
    // Tiles with lines: the tile layer and table exactly the tile view's.
    let over = exploration_surface(&report, &points, SurfaceView::TilesContours, &request).unwrap();
    assert!(over.problems(&[]).is_empty(), "{:?}", over.problems(&[]));
    assert_eq!(over.table("cells"), tiles.table("cells"));
    assert_eq!(over.layers[0], tiles.layers[0]);
    assert_eq!(
        over.analysis.as_deref(),
        Some("exploration_surface_tiles_contours")
    );
    for view in [
        SurfaceView::Contours,
        SurfaceView::FilledContours,
        SurfaceView::GradientContours,
    ] {
        let figure = exploration_surface(&report, &points, view, &request).unwrap();
        assert!(
            figure.problems(&[]).is_empty(),
            "{:?}",
            figure.problems(&[])
        );
        assert!(figure.table("cells").is_none());
        assert_eq!(figure.table("vertices").unwrap().rows(), 9);
        // The anchors stay above the contour layers.
        assert!(matches!(
            figure.layers.last().unwrap().geom,
            Geom::Reference { .. }
        ));
    }
    // A failed point is a vertex without a value: refused by default, masked on request.
    let (report, points) = surface(true);
    let refused =
        exploration_surface(&report, &points, SurfaceView::Contours, &request).unwrap_err();
    assert!(refused.contains("--contour-missing mask"), "{refused}");
    let masked = exploration_surface(
        &report,
        &points,
        SurfaceView::FilledContours,
        &ContourRequest {
            missing: MissingPolicy::Mask,
            ..ContourRequest::default()
        },
    )
    .unwrap();
    assert_eq!(
        masked.layer("bands").unwrap().stat.parameters["grid"]["masked_cells"],
        4
    );
    assert!(masked
        .notes
        .iter()
        .any(|n| n == "not drawn: point 4: no value"));
    // A slice over one coordinate has no contour view.
    let (report, points) = typed(self::report(), &self::points());
    let e = exploration_surface(&report, &points, SurfaceView::Contours, &request).unwrap_err();
    assert!(e.contains("over two coordinates"), "{e}");
}
