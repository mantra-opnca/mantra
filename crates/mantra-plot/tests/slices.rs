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

#[test]
fn a_point_off_the_grid_is_no_tile_and_refuses_a_contour_view_by_name() {
    use mantra_plot::contour::{ContourRequest, SurfaceView};
    use mantra_plot::slices::exploration_surface;
    let (report, mut points) = surface(false);
    points[4].grid_index = vec![];
    // Tiles: the other eight cells, the point without an index left out.
    let tiles = exploration_slice(&report, &points).unwrap();
    assert_eq!(numbers(&tiles, "cells", "value").len(), 8);
    let request = ContourRequest::default();
    assert_eq!(
        exploration_surface(&report, &points, SurfaceView::Contours, &request).unwrap_err(),
        "point 4 has no grid index: a contour view reads a tensor grid"
    );
    points[4].grid_index = vec![5, 0];
    assert_eq!(
        exploration_surface(&report, &points, SurfaceView::FilledContours, &request).unwrap_err(),
        "point 4's grid index (5, 0) is outside the exploration's axes"
    );
}

#[test]
fn a_summary_other_than_a_profile_set_draws_no_threshold() {
    let mut raw = report();
    raw["nuisance_treatment"] = json!("profiled");
    raw["summaries"] = json!([
        {"kind": "projections", "evaluand": "population_nll", "bins": 2, "reading": "minimum",
         "axes": [], "pairs": []},
        {"kind": "profile_confidence_set", "evaluand": "population_nll", "level": 0.9,
         "calibration": "chi_square", "degrees_of_freedom": 1, "threshold": 1.35,
         "reference_minimum": -20.0, "reference_minimum_source": "grid", "points_in_set": 5,
         "points_evaluated": 13, "lower_crossing": null, "upper_crossing": 2.0,
         "range_ended_before_lower_crossing": true, "range_ended_before_upper_crossing": false}
    ]);
    let (report, points) = typed(raw, &points());
    let figure = exploration_slice(&report, &points).unwrap();
    let thresholds: Vec<&str> = figure
        .layers
        .iter()
        .filter(|l| {
            matches!(
                l.geom,
                Geom::Reference {
                    line: ReferenceLine::Horizontal { .. }
                }
            )
        })
        .map(|l| l.name.as_str())
        .collect();
    assert_eq!(thresholds, ["90% profile set"]);
    assert_eq!(
        figure
            .notes
            .iter()
            .filter(|n| n.contains("profile set"))
            .collect::<Vec<_>>(),
        [
            "90% profile set (chi_square): the minimum -20.0000 plus 1.3500; crossings beyond the grid and 2.0000"
        ]
    );
}

/// A committed geometry report (`validation/geometry`), profile probes added where given.
fn geometry(probes: Option<Value>) -> mantra_geometry::GeometryReport {
    let mut raw: Value = serde_json::from_slice(
        &std::fs::read(
            Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("../../validation/geometry/reports/oral_geometry_report.json"),
        )
        .unwrap(),
    )
    .unwrap();
    if let Some(probes) = probes {
        raw["profile_probes"] = probes;
    }
    serde_json::from_value(raw).unwrap()
}

/// A probe of direction 2 whose points have the given statuses at `t = -0.2, ..., 0.2`.
fn probe(scaling: &str, statuses: [&str; 5], denominators: Value, error: Value) -> Value {
    let lambda = 3.0;
    let points: Vec<Value> = statuses
        .iter()
        .enumerate()
        .map(|(i, status)| {
            let t = (i as f64 - 2.0) * 0.1;
            json!({"t": t, "status": status, "profiled_objective": 1.0 + t * t,
                   "change_from_profile_at_zero": t * t,
                   "quadratic_prediction": 0.5 * t * t * lambda, "gradient_max_norm": 1e-9,
                   "failure": null})
        })
        .collect();
    json!({"direction_index": 2, "eigenvalue": lambda, "scaling": scaling, "chart_radius": 0.2,
           "capped": false, "unit_direction": [], "status": "ok",
           "nuisance_treatment": "profiled", "objective": "LaplaceContinuous",
           "anchor_objective": 1.0, "points": points, "denominators": denominators,
           "symmetric_mean_over_prediction": null, "error": error})
}

#[test]
fn a_geometry_report_s_spectrum_names_its_information_and_its_probes_are_panels() {
    use mantra_plot::slices::{geometry_spectrum, profile_probe_slices};
    use mantra_plot::GroupLayout;
    let report = geometry(None);
    let figure = geometry_spectrum("oral", &report);
    assert!(
        figure.problems(&[]).is_empty(),
        "{:?}",
        figure.problems(&[])
    );
    assert_eq!(figure.analysis.as_deref(), Some("geometry_spectrum"));
    let information = &report.information;
    assert!(
        figure.notes[0].contains(&format!(
            "({}; {})",
            information.expectation, information.random_effect_treatment
        )),
        "{:?}",
        figure.notes
    );
    let mut expected = report.spectrum.eigenvalues.clone();
    expected.sort_by(|a, b| b.total_cmp(a));
    let drawn = &figure.layers[0];
    assert_eq!(drawn.name, "oral");
    assert_eq!(
        numbers(&figure, drawn.table.as_deref().unwrap(), "y"),
        expected
    );
    let condition = report.spectrum.resolved_condition_number.unwrap();
    assert!(figure.notes.contains(&format!(
        "condition number over the resolved directions {condition:.3e}"
    )));
    assert!(figure.notes.iter().any(|n| n.contains(&format!(
        "numerical rank {} of {}",
        report.spectrum.numerical_rank,
        expected.len()
    ))));
    // The report holds no profile probes: refused, naming the request that adds them.
    let e = profile_probe_slices(&report, GroupLayout::Panels).unwrap_err();
    assert!(e.contains("`profile_probes`"), "{e}");

    // A probe that did not run is named; one whose points did not all converge is drawn with
    // each point's state, and its denominators are stated.
    let report = geometry(Some(json!([
        probe(
            "fixed_chart_radius",
            ["evaluated"; 5],
            Value::Null,
            json!("the explore chart has no coordinate `log_Q`")
        ),
        probe(
            "unit_information_distance",
            [
                "profile_not_converged",
                "evaluated",
                "evaluated",
                "evaluated",
                "profile_at_bound"
            ],
            json!({"requested": 5, "evaluated": 3, "profile_not_converged": 1,
                   "profile_at_bound": 1, "evaluation_failed": 0}),
            Value::Null
        ),
    ])));
    let figure = profile_probe_slices(&report, GroupLayout::Panels).unwrap();
    assert!(
        figure.problems(&[]).is_empty(),
        "{:?}",
        figure.problems(&[])
    );
    assert!(figure.notes.contains(
        &"direction 2, fixed chart radius (λ = 3.000e0): not run: the explore chart has no \
          coordinate `log_Q`"
            .to_string()
    ));
    assert!(figure.notes.contains(
        &"direction 2, unit information distance (λ = 3.000e0): 3 of 5 evaluated, 1 not \
          converged, 1 at a bound, 0 failed"
            .to_string()
    ));
    // Only the probe that ran has a table, its five points each with their state.
    assert!(figure.table("probe0").is_none());
    let table = figure.table("probe1").unwrap();
    let states: Vec<&str> = (0..table.rows())
        .map(|r| table.column("state").unwrap().values.text_at(r).unwrap())
        .collect();
    assert_eq!(
        states,
        [
            "profile not converged",
            "evaluated",
            "evaluated",
            "evaluated",
            "profile at a bound"
        ]
    );
    assert!(figure.notes.iter().any(|n| n.starts_with(&format!(
        "quadratic prediction from {}",
        serde_json::to_value(report.information.kind)
            .unwrap()
            .as_str()
            .unwrap()
    ))));
    // Overlaid, the two scalings share one panel in their own colours.
    let overlaid = profile_probe_slices(&report, GroupLayout::Overlay).unwrap();
    assert!(overlaid.facet.is_none());
    assert!(matches!(&overlaid.fill,
        Some(mantra_plot::ColorScale::Discrete { label, levels })
            if label == "direction" && levels.len() == 2));
}

#[test]
fn an_equal_aspect_is_declared_on_a_surface_over_two_coordinates_of_one_chart_only() {
    use mantra_plot::contour::{ContourRequest, SurfaceView};
    use mantra_plot::slices::{declare_equal_aspect, exploration_surface};
    use mantra_plot::Aspect;
    let (grid, grid_points) = surface(false);
    let request = ContourRequest::default();
    for view in [SurfaceView::Tiles, SurfaceView::FilledContours] {
        let mut figure = exploration_surface(&grid, &grid_points, view, &request).unwrap();
        let before = figure.digest();
        declare_equal_aspect(&mut figure, &grid).unwrap();
        assert_eq!(figure.aspect, Some(Aspect::Equal));
        assert_ne!(figure.digest(), before);
        assert!(
            figure.problems(&[]).is_empty(),
            "{:?}",
            figure.problems(&[])
        );
        assert!(figure
            .notes
            .iter()
            .any(|n| n.starts_with("equal aspect, as requested:") && n.contains("`log_positive`")));
    }
    // Two charts: no common unit to hold.
    let mut other = grid.clone();
    other.axes[1].chart = "declared_domain_chart".into();
    let mut figure =
        exploration_surface(&other, &grid_points, SurfaceView::Tiles, &request).unwrap();
    let e = declare_equal_aspect(&mut figure, &other).unwrap_err();
    assert!(
        e.contains("different charts (`log_positive` and `declared_domain_chart`)"),
        "{e}"
    );
    assert_eq!(figure.aspect, None);
    // One coordinate: a curve against the objective.
    let (one, one_points) = typed(report(), &points());
    let mut curve = exploration_slice(&one, &one_points).unwrap();
    let e = declare_equal_aspect(&mut curve, &one).unwrap_err();
    assert!(e.contains("this exploration scanned 1"), "{e}");
}
