//! The contour statistic (issue #351, `marching_squares_v1`): isolines and bands on analytical
//! grids, each test written to fail under the plausible wrong implementation it names (a fixed
//! saddle pairing, `>` for the exact-level rule, index-space interpolation on a nonuniform axis,
//! interpolation of untransformed values, holes concatenated into the outer ring, row-order
//! dependence), the refusals by name, and the views' figures drawn and refused where they must
//! be.

use mantra_plot::contour::{
    grid_figure, isoband, isolines, resolve_levels, ContourRequest, Grid, GridPoint, LevelRule,
    MissingPolicy, SurfaceView,
};
use mantra_plot::{Figure, Geom, OutOfRange, PaletteKind, Scale, Transform};

fn grid_of(xs: &[f64], ys: &[f64], f: impl Fn(f64, f64) -> f64) -> Vec<(f64, f64, Option<f64>)> {
    let mut out = Vec::new();
    for &y in ys {
        for &x in xs {
            out.push((x, y, Some(f(x, y))));
        }
    }
    out
}

fn grid(vertices: &[(f64, f64, Option<f64>)]) -> Grid {
    Grid::from_vertices(
        vertices,
        Transform::Linear,
        Transform::Linear,
        Transform::Linear,
        MissingPolicy::Refuse,
    )
    .unwrap()
}

fn steps(lo: f64, hi: f64, n: usize) -> Vec<f64> {
    (0..n)
        .map(|k| lo + (hi - lo) * k as f64 / (n - 1) as f64)
        .collect()
}

fn signed_area(points: &[GridPoint]) -> f64 {
    let n = points.len();
    (0..n)
        .map(|k| {
            let (a, b) = (points[k], points[(k + 1) % n]);
            a.u * b.v - b.u * a.v
        })
        .sum::<f64>()
        / 2.0
}

/// Whether two segments cross at a point interior to both.
fn proper_cross(a: GridPoint, b: GridPoint, c: GridPoint, d: GridPoint) -> bool {
    let orient = |p: GridPoint, q: GridPoint, r: GridPoint| {
        (q.u - p.u) * (r.v - p.v) - (q.v - p.v) * (r.u - p.u)
    };
    let (d1, d2) = (orient(a, b, c), orient(a, b, d));
    let (d3, d4) = (orient(c, d, a), orient(c, d, b));
    d1 * d2 < 0.0 && d3 * d4 < 0.0
}

fn simple(points: &[GridPoint]) -> bool {
    let n = points.len();
    for i in 0..n {
        for j in i + 1..n {
            if (j + 1) % n == i || (i + 1) % n == j {
                continue;
            }
            if proper_cross(
                points[i],
                points[(i + 1) % n],
                points[j],
                points[(j + 1) % n],
            ) {
                return false;
            }
        }
    }
    true
}

#[test]
fn a_plane_has_one_straight_open_isoline_running_with_the_higher_values_on_its_left() {
    // f = x: the level 0.5 is the vertical line x = 0.5 across every row.
    let ys = steps(0.0, 2.0, 5);
    let g = grid(&grid_of(&steps(0.0, 1.0, 3), &ys, |x, _| x));
    let lines = isolines(&g, 0.25).unwrap();
    assert_eq!(lines.components.len(), 1);
    let line = &lines.components[0];
    assert!(!line.closed);
    assert_eq!(line.points.len(), 5);
    assert!(line.points.iter().all(|p| p.x == 0.25));
    // Higher values (larger x) on the left: the line runs down the page.
    let yv: Vec<f64> = line.points.iter().map(|p| p.y).collect();
    assert_eq!(yv, [2.0, 1.5, 1.0, 0.5, 0.0]);
}

#[test]
fn a_nonuniform_axis_is_interpolated_in_its_own_coordinates() {
    // f = x on x = 0, 1, 3: the level 2 is at x = 2, halfway along the second edge in x and
    // not where an index-space interpolation (1.5 along the index) would put it.
    let g = grid(&grid_of(&[0.0, 1.0, 3.0], &[0.0, 1.0], |x, _| x));
    let lines = isolines(&g, 2.0).unwrap();
    assert!(lines.components[0].points.iter().all(|p| p.x == 2.0));
    // A transformed value scale is interpolated on it: f = 10^x crosses 10 at x = 1 and 100
    // at x = 2 on the log scale, which linear interpolation of 1, 10, 1000 would not.
    let xs = [0.0, 1.5, 3.0];
    let v = grid_of(&xs, &[0.0, 1.0], |x, _| mantra_types::math::powf(10.0, x));
    let g = Grid::from_vertices(
        &v,
        Transform::Linear,
        Transform::Linear,
        Transform::Log10,
        MissingPolicy::Refuse,
    )
    .unwrap();
    for (level, x) in [(10.0, 1.0), (100.0, 2.0)] {
        let lines = isolines(&g, level).unwrap();
        for p in &lines.components[0].points {
            assert!((p.x - x).abs() < 1e-12, "{level}: {}", p.x);
        }
    }
}

#[test]
fn a_circle_is_one_closed_ring_running_clockwise_and_its_bands_tile_the_grid() {
    let s = steps(-1.0, 1.0, 21);
    let g = grid(&grid_of(&s, &s, |x, y| x * x + y * y));
    let lines = isolines(&g, 0.5).unwrap();
    assert_eq!(lines.components.len(), 1);
    let ring = &lines.components[0];
    assert!(ring.closed);
    assert_eq!(ring.points.first(), ring.points.last());
    // Higher values outside: clockwise, the enclosed area near pi r^2 = pi / 2.
    let area = signed_area(&ring.points[..ring.points.len() - 1]);
    assert!(area < 0.0);
    assert!(
        (area.abs() - std::f64::consts::PI * 0.5).abs() < 0.01,
        "{area}"
    );
    // Bands below, between and above two levels partition the square.
    let edges = [None, Some(0.25), Some(0.5), None];
    let mut total = 0.0;
    for k in 0..3 {
        let band = isoband(&g, edges[k], edges[k + 1]).unwrap();
        for piece in &band.pieces {
            assert!(piece.area > 0.0, "a piece runs counterclockwise");
            assert!(simple(&piece.points));
            assert!((signed_area(&piece.points) - piece.area).abs() < 1e-15);
        }
        total += band.area;
    }
    assert!((total - 4.0).abs() < 1e-12, "{total}");
    let disc = isoband(&g, None, Some(0.25)).unwrap();
    assert_eq!((disc.components, disc.holes), (1, 0));
    // The annulus between the two levels is one component with one hole, its area the
    // difference of the discs the chords enclose.
    let annulus = isoband(&g, Some(0.25), Some(0.5)).unwrap();
    assert_eq!((annulus.components, annulus.holes), (1, 1));
    let inner = isoband(&g, None, Some(0.25)).unwrap().area;
    let outer = isoband(&g, None, Some(0.5)).unwrap().area;
    assert!((annulus.area - (outer - inner)).abs() < 1e-12);
    // The square less the disc: one component with a hole.
    let outside = isoband(&g, Some(0.5), None).unwrap();
    assert_eq!((outside.components, outside.holes), (1, 1));
}

#[test]
fn two_bumps_are_two_components_and_every_piece_of_a_band_is_simple() {
    let s = steps(-2.0, 2.0, 25);
    let bump = |x: f64, y: f64, cx: f64| mantra_types::math::exp(-((x - cx).powi(2) + y * y) * 3.0);
    let g = grid(&grid_of(&s, &s, |x, y| bump(x, y, -0.9) + bump(x, y, 0.9)));
    let band = isoband(&g, Some(0.5), None).unwrap();
    assert_eq!((band.components, band.holes), (2, 0));
    assert_eq!(isolines(&g, 0.5).unwrap().components.len(), 2);
    // Between the bumps' rings, the background band is one component with two holes.
    let below = isoband(&g, Some(0.05), Some(0.5)).unwrap();
    assert_eq!((below.components, below.holes), (1, 2));
}

#[test]
fn a_saddle_cell_is_resolved_by_the_asymptotic_decider_both_ways() {
    // Corners counterclockwise from the lower left: (0,0) 1, (1,0) 0, (1,1) w11, (0,1) 0.
    let cell = |w11: f64| {
        grid(&[
            (0.0, 0.0, Some(1.0)),
            (1.0, 0.0, Some(0.0)),
            (1.0, 1.0, Some(w11)),
            (0.0, 1.0, Some(0.0)),
        ])
    };
    // w11 = 1: the saddle value (1 - 0) / 2 = 0.5 is on the level, so above under the
    // half-open rule: the above corners are joined, one band piece, the chords cutting off the
    // below corners (1,0) and (0,1).
    let joined = cell(1.0);
    let band = isoband(&joined, Some(0.5), None).unwrap();
    assert_eq!(band.pieces.len(), 1);
    assert_eq!(band.components, 1);
    assert!((band.area - 0.75).abs() < 1e-12, "{}", band.area);
    let lines = isolines(&joined, 0.5).unwrap();
    assert_eq!(lines.components.len(), 2);
    for line in &lines.components {
        let ends: Vec<(f64, f64)> = line.points.iter().map(|p| (p.x, p.y)).collect();
        // Each line cuts off a below corner: its ends are on the edges meeting there.
        assert!(
            ends.contains(&(0.5, 0.0)) && ends.contains(&(1.0, 0.5))
                || ends.contains(&(0.0, 0.5)) && ends.contains(&(0.5, 1.0)),
            "{ends:?}"
        );
    }
    // w11 = 0.8: the saddle value 0.8 / 1.8 is below 0.5: the above corners are apart.
    let apart = cell(0.8);
    let band = isoband(&apart, Some(0.5), None).unwrap();
    assert_eq!(band.pieces.len(), 2);
    assert_eq!(band.components, 2);
    for line in &isolines(&apart, 0.5).unwrap().components {
        let ends: Vec<(f64, f64)> = line.points.iter().map(|p| (p.x, p.y)).collect();
        assert!(
            ends.contains(&(0.5, 0.0)) && ends.contains(&(0.0, 0.5))
                || ends.contains(&(1.0, 0.625)) && ends.contains(&(0.625, 1.0)),
            "{ends:?}"
        );
    }
}

#[test]
fn a_vertex_on_a_level_is_above_it() {
    // A ridge exactly at the level: under the half-open rule the ridge vertices are above, so
    // the level is drawn along the ridge (two open lines, one each side) and its band has zero
    // area; under a strict `>` there would be no line at all.
    let g = grid(&grid_of(&[0.0, 1.0, 2.0], &[0.0, 1.0], |x, _| {
        1.0 - (x - 1.0).abs()
    }));
    let lines = isolines(&g, 1.0).unwrap();
    assert_eq!(lines.components.len(), 2);
    for line in &lines.components {
        assert!(line.points.iter().all(|p| p.x == 1.0));
    }
    let band = isoband(&g, Some(1.0), None).unwrap();
    assert_eq!(band.pieces.len(), 0);
    assert_eq!(band.degenerate_pieces, 2);
    // A crossing at a vertex is that vertex exactly, and a line through it stays one line.
    let g = grid(&grid_of(&[0.0, 1.0, 2.0], &[0.0, 1.0, 2.0], |x, y| x + y));
    let lines = isolines(&g, 2.0).unwrap();
    assert_eq!(lines.components.len(), 1);
    let pts: Vec<(f64, f64)> = lines.components[0]
        .points
        .iter()
        .map(|p| (p.x, p.y))
        .collect();
    assert_eq!(pts, [(0.0, 2.0), (1.0, 1.0), (2.0, 0.0)]);
}

#[test]
fn the_grid_is_reconstructed_whatever_order_its_rows_come_in() {
    let xs = [3.0, 1.0, 0.0, 2.5];
    let ys = [1.0, -1.0, 0.5];
    let mut v = grid_of(&xs, &ys, |x, y| x * x - y);
    let request = ContourRequest {
        levels: LevelRule::Explicit(vec![0.5, 2.0, 4.0]),
        ..ContourRequest::default()
    };
    let build = |v: &[(f64, f64, Option<f64>)], view| {
        grid_figure(
            "t",
            Scale::continuous("x"),
            Scale::continuous("y"),
            "f",
            None,
            v,
            view,
            &request,
        )
        .unwrap()
    };
    for view in [
        SurfaceView::Contours,
        SurfaceView::FilledContours,
        SurfaceView::TilesContours,
        SurfaceView::GradientContours,
    ] {
        let a = build(&v, view);
        let mut w = v.clone();
        w.reverse();
        w.rotate_left(5);
        assert_eq!(a.digest(), build(&w, view).digest(), "{}", view.name());
        assert!(a.problems(&[]).is_empty(), "{:?}", a.problems(&[]));
    }
    v.sort_by(|a, b| a.0.total_cmp(&b.0));
    let g = grid(&v);
    assert_eq!(g.xs, [0.0, 1.0, 2.5, 3.0]);
    assert_eq!(g.ys, [-1.0, 0.5, 1.0]);
}

#[test]
fn irregular_scattered_repeated_and_unplaceable_input_is_refused_by_name() {
    let mut v = grid_of(&[0.0, 1.0, 2.0], &[0.0, 1.0], |x, _| x);
    v.pop();
    let e = Grid::from_vertices(
        &v,
        Transform::Linear,
        Transform::Linear,
        Transform::Linear,
        MissingPolicy::Refuse,
    )
    .unwrap_err();
    assert!(e.0.contains("irregular or scattered"), "{e}");
    let scattered: Vec<(f64, f64, Option<f64>)> = (0..6)
        .map(|k| {
            (
                k as f64 * 0.37,
                mantra_types::math::sin(k as f64 * 1.3),
                Some(k as f64),
            )
        })
        .collect();
    let e = Grid::from_vertices(
        &scattered,
        Transform::Linear,
        Transform::Linear,
        Transform::Linear,
        MissingPolicy::Mask,
    )
    .unwrap_err();
    assert!(e.0.contains("irregular or scattered"), "{e}");
    let mut v = grid_of(&[0.0, 1.0], &[0.0, 1.0], |x, _| x);
    v.push((1.0, 1.0, Some(3.0)));
    let e = Grid::from_vertices(
        &v,
        Transform::Linear,
        Transform::Linear,
        Transform::Linear,
        MissingPolicy::Refuse,
    )
    .unwrap_err();
    assert!(e.0.contains("appears twice"), "{e}");
    let e = Grid::from_vertices(
        &grid_of(&[0.0], &[0.0, 1.0], |x, _| x),
        Transform::Linear,
        Transform::Linear,
        Transform::Linear,
        MissingPolicy::Refuse,
    )
    .unwrap_err();
    assert!(e.0.contains("at least two distinct coordinates"), "{e}");
    let e = Grid::from_vertices(
        &grid_of(&[0.0, 1.0], &[0.0, 1.0], |x, _| x - 0.5),
        Transform::Linear,
        Transform::Linear,
        Transform::Log10,
        MissingPolicy::Refuse,
    )
    .unwrap_err();
    assert!(
        e.0.contains("outside the value scale's log10 transform"),
        "{e}"
    );
}

#[test]
fn a_vertex_without_a_value_is_refused_or_its_cells_are_masked_and_counted() {
    let s = steps(0.0, 4.0, 5);
    let mut v = grid_of(&s, &s, |x, y| x + y);
    // The vertex (2, 2): its four cells are masked.
    v[12].2 = None;
    let e = Grid::from_vertices(
        &v,
        Transform::Linear,
        Transform::Linear,
        Transform::Linear,
        MissingPolicy::Refuse,
    )
    .unwrap_err();
    assert!(e.0.contains("--contour-missing mask"), "{e}");
    let g = Grid::from_vertices(
        &v,
        Transform::Linear,
        Transform::Linear,
        Transform::Linear,
        MissingPolicy::Mask,
    )
    .unwrap();
    assert_eq!((g.masked_cells(), g.missing_vertices()), (4, 1));
    // The diagonal x + y = 4 runs through the mask: it is two open lines, stopped at it.
    let lines = isolines(&g, 4.0).unwrap();
    assert_eq!(lines.components.len(), 2);
    assert!(lines.components.iter().all(|c| !c.closed));
    // The bands cover the square less the four masked cells.
    let total: f64 = [(None, Some(4.0)), (Some(4.0), None)]
        .iter()
        .map(|(a, b)| isoband(&g, *a, *b).unwrap().area)
        .sum();
    assert!((total - 12.0).abs() < 1e-12, "{total}");
    // The band above 4 has the masked square as a notch, not a hole: it meets the grid's
    // boundary only through the mask's corner, so it is one component without a hole.
    let upper = isoband(&g, Some(4.0), None).unwrap();
    assert_eq!(upper.holes, 0);
}

#[test]
fn generated_levels_are_deterministic_and_inside_the_range() {
    let s = steps(0.0, 1.0, 11);
    let g = grid(&grid_of(&s, &[0.0, 1.0], |x, _| x));
    assert_eq!(
        resolve_levels(&g, &LevelRule::Pretty(5)).unwrap(),
        [0.2, 0.4, 0.6, 0.8]
    );
    assert_eq!(
        resolve_levels(&g, &LevelRule::Pretty(10)).unwrap(),
        [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
    );
    assert_eq!(
        resolve_levels(&g, &LevelRule::Equal(3)).unwrap(),
        [0.25, 0.5, 0.75]
    );
    // Type 7 quantiles of the 22 values (each of 0, 0.1, ..., 1 twice).
    let q = resolve_levels(&g, &LevelRule::Quantile(1)).unwrap();
    assert!((q[0] - 0.5).abs() < 1e-12, "{q:?}");
    assert_eq!(
        LevelRule::parse("0.5, 1,2").unwrap(),
        LevelRule::Explicit(vec![0.5, 1.0, 2.0])
    );
    assert!(LevelRule::parse("pretty:0").is_err());
    assert!(LevelRule::parse("sixteen").is_err());
    assert!(resolve_levels(&g, &LevelRule::Explicit(vec![0.5, 0.5])).is_err());
}

fn view(v: &[(f64, f64, Option<f64>)], view: SurfaceView, request: &ContourRequest) -> Figure {
    grid_figure(
        "surface",
        Scale::continuous("x"),
        Scale::continuous("y"),
        "f",
        Some("mg/L"),
        v,
        view,
        request,
    )
    .unwrap()
}

#[test]
fn each_view_records_its_statistic_and_the_terminal_refuses_it_by_name() {
    let s = steps(-1.0, 1.0, 9);
    let v = grid_of(&s, &s, |x, y| x * x + y * y);
    let request = ContourRequest {
        levels: LevelRule::Explicit(vec![0.25, 0.5, 0.8]),
        ..ContourRequest::default()
    };
    for (kind, stats) in [
        (SurfaceView::Contours, vec!["isolines"]),
        (SurfaceView::FilledContours, vec!["isobands"]),
        (SurfaceView::TilesContours, vec!["identity", "isolines"]),
        (
            SurfaceView::GradientContours,
            vec!["bilinear_field", "isolines"],
        ),
    ] {
        let figure = view(&v, kind, &request);
        assert!(
            figure.problems(&[]).is_empty(),
            "{:?}",
            figure.problems(&[])
        );
        let recorded: Vec<&str> = figure
            .layers
            .iter()
            .map(|l| l.stat.transform.as_str())
            .collect();
        assert_eq!(recorded, stats, "{}", kind.name());
        for layer in &figure.layers {
            if layer.stat.transform != "identity" {
                let p = &layer.stat.parameters;
                assert_eq!(p["saddle_policy"], "asymptotic_decider");
                assert_eq!(p["exact_level_policy"], "stable_half_open");
                assert_eq!(p["missing_policy"], "refuse");
                assert_eq!(p["levels"], serde_json::json!([0.25, 0.5, 0.8]));
                assert_eq!(p["grid"]["nx"], 9);
            }
        }
        let flat = mantra_plot::flat(&figure);
        assert!(flat.series.is_empty(), "{}", kind.name());
        assert!(
            flat.notes[0].contains("is a contour view"),
            "{:?}",
            flat.notes
        );
        // The colour scale names its limits, level ticks and out-of-range rule.
        match &figure.fill {
            Some(mantra_plot::ColorScale::Continuous {
                limits,
                breaks,
                steps,
                out_of_range,
                unit,
                ..
            }) => {
                assert_eq!(*limits, Some([0.0, 2.0]));
                assert_eq!(breaks.as_deref(), Some(&[0.25, 0.5, 0.8][..]));
                // The limits are the values' range: no value is beyond them, so no rule is drawn.
                assert_eq!(*out_of_range, None);
                assert_eq!(unit.as_deref(), Some("mg/L"));
                assert_eq!(
                    steps.is_some(),
                    kind == SurfaceView::FilledContours,
                    "{}",
                    kind.name()
                );
            }
            other => panic!("{other:?}"),
        }
    }
    // The band layer's records: each band's components and holes, its area, and the bands'
    // areas summing to the grid's.
    let filled = view(&v, SurfaceView::FilledContours, &request);
    let bands = filled.layer("bands").unwrap();
    assert!(bands.tiled);
    let records = bands.stat.parameters["bands"].as_array().unwrap();
    assert_eq!(records.len(), 4);
    let holes: Vec<u64> = records
        .iter()
        .map(|r| r["holes"].as_u64().unwrap())
        .collect();
    assert_eq!(holes, [0, 1, 1, 1]);
    let total: f64 = records.iter().map(|r| r["area"].as_f64().unwrap()).sum();
    assert!((total - 4.0).abs() < 1e-12);
    assert!((bands.stat.parameters["total_area"].as_f64().unwrap() - 4.0).abs() < 1e-12);
}

#[test]
fn limits_clip_or_extend_the_bands_and_a_diverging_palette_needs_its_midpoint() {
    let s = steps(-1.0, 1.0, 9);
    let v = grid_of(&s, &s, |x, y| x + y);
    let request = ContourRequest {
        levels: LevelRule::Explicit(vec![-0.5, 0.0, 0.5]),
        limits: Some([-1.0, 1.0]),
        palette: PaletteKind::Diverging,
        midpoint: Some(0.0),
        out_of_range: OutOfRange::Clip,
        ..ContourRequest::default()
    };
    let clipped = view(&v, SurfaceView::FilledContours, &request);
    let records = clipped.layer("bands").unwrap().stat.parameters["bands"]
        .as_array()
        .unwrap()
        .clone();
    let ranges: Vec<&str> = records
        .iter()
        .map(|r| r["range"].as_str().unwrap())
        .collect();
    assert_eq!(ranges, ["under", "in", "in", "in", "in", "over"]);
    let drawn: Vec<bool> = records
        .iter()
        .map(|r| r["drawn"].as_bool().unwrap())
        .collect();
    assert_eq!(drawn, [false, true, true, true, true, false]);
    // Under and over are the triangles beyond x + y = -1 and 1: an eighth of the square each.
    for k in [0, 5] {
        assert!((records[k]["area"].as_f64().unwrap() - 0.5).abs() < 1e-12);
    }
    let extended = view(
        &v,
        SurfaceView::FilledContours,
        &ContourRequest {
            out_of_range: OutOfRange::Extend,
            ..request.clone()
        },
    );
    let records = extended.layer("bands").unwrap().stat.parameters["bands"]
        .as_array()
        .unwrap()
        .clone();
    assert_eq!(records[0]["fill_value"], -1.0);
    assert_eq!(records[5]["fill_value"], 1.0);
    assert!(records.iter().all(|r| r["drawn"].as_bool().unwrap()));
    let e = grid_figure(
        "s",
        Scale::continuous("x"),
        Scale::continuous("y"),
        "f",
        None,
        &v,
        SurfaceView::Contours,
        &ContourRequest {
            midpoint: None,
            ..request.clone()
        },
    )
    .unwrap_err();
    assert!(e.0.contains("needs its midpoint"), "{e}");
    let e = grid_figure(
        "s",
        Scale::continuous("x"),
        Scale::continuous("y"),
        "f",
        None,
        &v,
        SurfaceView::Contours,
        &ContourRequest {
            levels: LevelRule::Explicit(vec![1.5]),
            ..request
        },
    )
    .unwrap_err();
    assert!(e.0.contains("outside the limits"), "{e}");
}

#[test]
fn the_field_layer_reads_the_grid_vertices_and_records_its_sampling() {
    let s = steps(0.0, 1.0, 4);
    let v = grid_of(&s, &s, |x, y| x * y);
    let figure = view(
        &v,
        SurfaceView::GradientContours,
        &ContourRequest::default(),
    );
    let field = figure.layer("field").unwrap();
    assert!(matches!(field.geom, Geom::Field { strip_height, .. } if strip_height == 1.0));
    assert_eq!(field.stat.algorithm.as_deref(), Some("bilinear_v1"));
    assert_eq!(
        field.stat.parameters["layer_order"],
        serde_json::json!(["field", "isolines"])
    );
    assert_eq!(figure.table("vertices").unwrap().rows(), 16);
    // A table that is not a complete grid is refused by the specification itself.
    let mut broken = figure.clone();
    let table = broken
        .tables
        .iter_mut()
        .find(|t| t.id == "vertices")
        .unwrap();
    for c in table.columns.iter_mut() {
        if let mantra_plot::ColumnValues::Number { data } = &mut c.values {
            data.pop();
        }
    }
    let problems = broken.problems(&[]);
    assert!(
        problems
            .iter()
            .any(|p| p.message.contains("not a rectilinear grid")),
        "{problems:?}"
    );
}

fn svg(figure: &Figure) -> String {
    let theme =
        mantra_plot_spec::theme::resolve(&mantra_plot_spec::Theme::built_in("light").unwrap(), &[])
            .unwrap();
    mantra_plot_render::render_svg(
        figure,
        &theme,
        &mantra_plot_render::RenderSettings::default(),
    )
    .unwrap()
    .svg
}

fn layer_svg<'a>(svg: &'a str, id: &str) -> &'a str {
    svg.split(&format!("id=\"layer-{id}-all\""))
        .nth(1)
        .unwrap()
        .split("</g>")
        .next()
        .unwrap()
}

#[test]
fn the_renderer_draws_one_path_per_band_colour_exact_field_strips_and_the_colour_bar_marks() {
    let s = steps(0.0, 2.0, 15);
    let v = grid_of(&s, &s, |x, y| x + y);
    let request = ContourRequest {
        levels: LevelRule::Explicit(vec![1.0, 1.5, 2.0, 2.5]),
        limits: Some([0.5, 3.0]),
        ..ContourRequest::default()
    };
    // Filled: one path per band colour (seven bands: under, five in range, over), however many
    // pieces each has; a tick per level; an extension mark at each end, values lying beyond both.
    let filled = svg(&view(&v, SurfaceView::FilledContours, &request));
    let bands = layer_svg(&filled, "bands");
    assert_eq!(bands.matches("<path").count(), 7, "{bands}");
    assert_eq!(bands.matches("data-pieces=\"").count(), 7);
    assert_eq!(filled.matches("data-break=").count(), 4);
    assert_eq!(filled.matches("data-extension=\"true\"").count(), 2);
    // Under `clip` the bands beyond the limits are not drawn; the bar marks no extension.
    let clip = ContourRequest {
        out_of_range: OutOfRange::Clip,
        ..request.clone()
    };
    let clipped = svg(&view(&v, SurfaceView::FilledContours, &clip));
    assert_eq!(layer_svg(&clipped, "bands").matches("<path").count(), 5);
    assert_eq!(clipped.matches("data-extension=").count(), 0);
    // The field: a gradient per strip, each strip filled by its own, and under `clip`
    // transparent stops beyond the limits.
    let field = svg(&view(&v, SurfaceView::GradientContours, &request));
    let gradients = field.matches("<linearGradient").count();
    assert!(gradients > 100, "{gradients}");
    assert_eq!(field.matches("fill=\"url(#field-").count(), gradients);
    assert!(!field.contains("stop-opacity=\"0\""));
    let field = svg(&view(&v, SurfaceView::GradientContours, &clip));
    assert!(field.contains("stop-opacity=\"0\""));
    // Coloured isolines keep an ink casing under each component.
    let lines = svg(&view(&v, SurfaceView::Contours, &request));
    let components: usize = [1.0, 1.5, 2.0, 2.5]
        .iter()
        .map(|l| isolines(&grid(&v), *l).unwrap().components.len())
        .sum();
    assert_eq!(lines.matches("data-casing=\"true\"").count(), components);
}

/// `grid_figure`'s refusal, the statistic's message.
fn refused(v: &[(f64, f64, Option<f64>)], kind: SurfaceView, request: &ContourRequest) -> String {
    grid_figure(
        "s",
        Scale::continuous("x"),
        Scale::continuous("y"),
        "f",
        None,
        v,
        kind,
        request,
    )
    .unwrap_err()
    .0
}

fn with_levels(levels: LevelRule) -> ContourRequest {
    ContourRequest {
        levels,
        ..ContourRequest::default()
    }
}

#[test]
fn each_level_rule_is_recorded_and_named_in_the_figure() {
    assert_eq!(LevelRule::parse("equal:3").unwrap(), LevelRule::Equal(3));
    assert_eq!(
        LevelRule::parse(" quantile:4").unwrap(),
        LevelRule::Quantile(4)
    );
    assert_eq!(
        LevelRule::parse("equal:65").unwrap_err().0,
        "`equal:65` needs a level count from 1 to 64"
    );
    let s = steps(0.0, 1.0, 5);
    let v = grid_of(&s, &s, |x, y| x + y);
    for (rule, record, named) in [
        (
            LevelRule::Equal(3),
            serde_json::json!({"rule": "equal", "count": 3, "scale": "transformed"}),
            "levels 0.5, 1, 1.5 (3 equal steps)",
        ),
        (
            LevelRule::Quantile(1),
            serde_json::json!({"rule": "quantile", "count": 1, "type": 7}),
            "levels 1 (1 quantiles)",
        ),
        (
            LevelRule::Pretty(3),
            serde_json::json!({"rule": "pretty", "count": 3, "scale": "transformed"}),
            "levels 0.5, 1, 1.5 (pretty, about 3)",
        ),
    ] {
        let figure = view(&v, SurfaceView::Contours, &with_levels(rule.clone()));
        assert_eq!(
            figure.layers[0].stat.parameters["level_rule"], record,
            "{rule:?}"
        );
        assert!(
            figure.notes[0].starts_with(&format!("contours view (marching_squares_v1): {named};")),
            "{:?}",
            figure.notes
        );
    }
    // A quantile repeated by tied values is kept once: three quantiles of fifteen zeros and a
    // one are all zero.
    let s4 = steps(0.0, 3.0, 4);
    let peak = grid(&grid_of(&s4, &s4, |x, y| {
        if x == 3.0 && y == 3.0 {
            1.0
        } else {
            0.0
        }
    }));
    assert_eq!(
        resolve_levels(&peak, &LevelRule::Quantile(3)).unwrap(),
        [0.0]
    );
}

#[test]
fn a_level_rule_that_places_no_level_is_refused_by_name() {
    let s = steps(0.0, 1.0, 3);
    let flat = grid(&grid_of(&s, &s, |_, _| 5.0));
    for rule in [
        LevelRule::Pretty(4),
        LevelRule::Equal(2),
        LevelRule::Quantile(2),
    ] {
        assert_eq!(
            resolve_levels(&flat, &rule).unwrap_err().0,
            "every value of the grid is 5: a level generator needs a range; declare the levels",
            "{rule:?}"
        );
    }
    let ramp = grid(&grid_of(&s, &s, |x, _| x));
    assert_eq!(
        resolve_levels(&ramp, &LevelRule::Explicit(vec![]))
            .unwrap_err()
            .0,
        "no level is declared"
    );
    assert_eq!(
        resolve_levels(&ramp, &LevelRule::Explicit(vec![0.5, f64::NAN]))
            .unwrap_err()
            .0,
        "the level NaN is not a finite value of the value scale's linear transform"
    );
    // A step of 5 times a power of ten: a third of the range is 0.33, so the step is 0.5.
    assert_eq!(resolve_levels(&ramp, &LevelRule::Pretty(3)).unwrap(), [0.5]);
    // A step of 10 times a power of ten: the range 0.75 over one level is 0.75, so the step is
    // 1 and no multiple of it is strictly inside the range.
    let short = grid(&grid_of(&s, &s, |x, _| 0.75 * x));
    assert_eq!(
        resolve_levels(&short, &LevelRule::Pretty(1)).unwrap_err().0,
        "the level rule placed no level inside the grid's range"
    );
}

#[test]
fn limits_and_midpoints_that_cannot_colour_the_levels_are_refused_by_name() {
    let s = steps(0.0, 1.0, 3);
    let v = grid_of(&s, &s, |x, y| x + y);
    let declared = ContourRequest {
        levels: LevelRule::Explicit(vec![1.0]),
        ..ContourRequest::default()
    };
    assert_eq!(
        refused(
            &v,
            SurfaceView::Contours,
            &ContourRequest {
                limits: Some([1.0, 0.0]),
                ..declared.clone()
            }
        ),
        "the limits [1, 0] are not increasing finite values"
    );
    let positive = grid_of(&s, &s, |x, y| 1.0 + x + y);
    assert_eq!(
        refused(
            &positive,
            SurfaceView::FilledContours,
            &ContourRequest {
                limits: Some([-1.0, 10.0]),
                value_transform: Transform::Log10,
                levels: LevelRule::Explicit(vec![2.0]),
                ..ContourRequest::default()
            }
        ),
        "the limits [-1, 10] are outside the value scale's log10 transform"
    );
    // A flat grid's only level is its value: the colour scale has no range to spread.
    let flat = grid_of(&s, &s, |_, _| 5.0);
    assert_eq!(
        refused(
            &flat,
            SurfaceView::Contours,
            &with_levels(LevelRule::Explicit(vec![5.0]))
        ),
        "the colour scale's limits [5, 5] are empty: declare limits"
    );
    assert_eq!(
        refused(
            &v,
            SurfaceView::Contours,
            &ContourRequest {
                midpoint: Some(3.0),
                ..declared.clone()
            }
        ),
        "the midpoint 3 is not inside the limits [0, 2]"
    );
    // Inside the limits, a midpoint of a sequential palette is recorded.
    let figure = view(
        &v,
        SurfaceView::Contours,
        &ContourRequest {
            midpoint: Some(1.5),
            ..declared
        },
    );
    assert_eq!(figure.layers[0].stat.parameters["midpoint"], 1.5);
}

#[test]
fn a_contour_view_refuses_the_tile_view_another_transform_and_a_flat_strip() {
    use mantra_plot::contour::add_contour_view;
    let s = steps(1.0, 2.0, 3);
    let g = grid(&grid_of(&s, &s, |x, y| x * y));
    let mut figure = Figure::new("s", Scale::continuous("x"), Scale::continuous("y"));
    let request = ContourRequest::default();
    let mut add = |view: SurfaceView, request: &ContourRequest| {
        add_contour_view(&mut figure, &g, view, request, "f", None)
            .unwrap_err()
            .0
    };
    assert_eq!(
        add(SurfaceView::Tiles, &request),
        "the tile view is not a contour view"
    );
    assert_eq!(
        add(
            SurfaceView::Contours,
            &ContourRequest {
                value_transform: Transform::Log10,
                ..request.clone()
            }
        ),
        "the grid and the request name different value transforms"
    );
    for height in [0.0, -1.0, f64::INFINITY] {
        assert_eq!(
            add(
                SurfaceView::GradientContours,
                &ContourRequest {
                    strip_height: height,
                    ..request.clone()
                }
            ),
            format!("a field's strip height of {height} CSS pixels is not positive")
        );
    }
    // Nothing was added by a refused view.
    assert!(figure.layers.is_empty() && figure.tables.is_empty());
}

#[test]
fn positions_and_levels_outside_their_transforms_are_refused_by_name() {
    let mut v = grid_of(&[0.0, 1.0], &[0.0, 1.0], |x, _| x);
    v[1].0 = f64::NAN;
    let e = Grid::from_vertices(
        &v,
        Transform::Linear,
        Transform::Linear,
        Transform::Linear,
        MissingPolicy::Refuse,
    )
    .unwrap_err();
    assert_eq!(e.0, "vertex 1: the position (NaN, 0) is not finite");
    let e = Grid::from_vertices(
        &grid_of(&[0.0, 1.0], &[-1.0, 1.0], |x, _| x),
        Transform::Linear,
        Transform::Sqrt,
        Transform::Linear,
        MissingPolicy::Refuse,
    )
    .unwrap_err();
    assert_eq!(e.0, "y = -1 is outside the y axis's sqrt transform");
    let logged = Grid::from_vertices(
        &grid_of(&[0.0, 1.0], &[0.0, 1.0], |x, _| 1.0 + x),
        Transform::Linear,
        Transform::Linear,
        Transform::Log10,
        MissingPolicy::Refuse,
    )
    .unwrap();
    assert_eq!(
        isolines(&logged, -1.0).unwrap_err().0,
        "the level -1 is outside the value scale's log10 transform"
    );
    assert_eq!(
        isoband(&logged, Some(0.0), Some(1.5)).unwrap_err().0,
        "the level 0 is outside the value scale's log10 transform"
    );
    let e = isoband(&logged, Some(1.5), Some(1.2)).unwrap_err();
    assert_eq!(
        e.0,
        "the band [Some(1.5), Some(1.2)) is empty: its lower level is not below its upper"
    );
    // The figure builder refuses what the grid refuses.
    let mut short = grid_of(&[0.0, 1.0, 2.0], &[0.0, 1.0], |x, _| x);
    short.pop();
    assert!(
        refused(&short, SurfaceView::Tiles, &ContourRequest::default())
            .contains("irregular or scattered")
    );
}

#[test]
fn a_peak_exactly_on_a_level_is_a_degenerate_component_dropped_and_counted() {
    // The centre is the only vertex at or above 1: each of its four cells has a segment of zero
    // length at it, which join to one ring of a single point.
    let s = steps(0.0, 2.0, 3);
    let g = grid(&grid_of(&s, &s, |x, y| {
        if x == 1.0 && y == 1.0 {
            1.0
        } else {
            0.0
        }
    }));
    let lines = isolines(&g, 1.0).unwrap();
    assert_eq!(lines.segments, 4);
    assert!(lines.components.is_empty());
    assert_eq!(lines.degenerate, 1);
    // Just under the peak, the same cells hold a proper closed ring around it.
    let lines = isolines(&g, 0.5).unwrap();
    assert_eq!((lines.components.len(), lines.degenerate), (1, 0));
    assert!(lines.components[0].closed);
}

#[test]
fn the_tile_view_of_a_grid_is_a_cell_per_vertex_with_a_value() {
    let xs = [0.0, 1.0, 3.0];
    let ys = [0.0, 2.0];
    let mut v = grid_of(&xs, &ys, |x, y| x + y);
    // The vertex (1, 2) has no value: masked, it is no cell; refused by default.
    v[4].2 = None;
    let masked = ContourRequest {
        missing: MissingPolicy::Mask,
        ..ContourRequest::default()
    };
    let figure = view(&v, SurfaceView::Tiles, &masked);
    assert!(
        figure.problems(&[]).is_empty(),
        "{:?}",
        figure.problems(&[])
    );
    assert_eq!(figure.analysis.as_deref(), Some("grid_tiles"));
    assert!(figure.table("vertices").is_none());
    let cells = figure.table("cells").unwrap();
    let column = |name: &str| -> Vec<f64> {
        let c = cells.column(name).unwrap();
        (0..c.values.len())
            .map(|r| c.values.number_at(r).unwrap())
            .collect()
    };
    assert_eq!(column("value"), [0.0, 1.0, 3.0, 2.0, 5.0]);
    // Each cell reaches halfway to its neighbours, as far again at the grid's edge.
    assert_eq!(column("xmin"), [-0.5, 0.5, 2.0, -0.5, 2.0]);
    assert_eq!(column("xmax"), [0.5, 2.0, 4.0, 0.5, 4.0]);
    assert_eq!(column("ymin"), [-1.0, -1.0, -1.0, 1.0, 1.0]);
    assert_eq!(column("ymax"), [1.0, 1.0, 1.0, 3.0, 3.0]);
    assert!(matches!(&figure.fill,
        Some(mantra_plot::ColorScale::Continuous { label, .. }) if label == "f"));
    assert!(refused(&v, SurfaceView::Tiles, &ContourRequest::default())
        .contains("--contour-missing mask"));
    // Under contour lines the tiles are the same cells.
    let over = view(&v, SurfaceView::TilesContours, &masked);
    assert_eq!(over.table("cells"), figure.table("cells"));
    assert_eq!(over.analysis.as_deref(), Some("grid_tiles_contours"));
}

#[test]
fn a_generated_rule_places_its_levels_inside_declared_limits() {
    // The values span [0, 2]; limits narrower than that once made the default `pretty:8` place
    // levels beyond them, which the limits check then refused.
    let s = steps(0.0, 1.0, 5);
    let v = grid_of(&s, &s, |x, y| x + y);
    let narrow = |levels: LevelRule| ContourRequest {
        levels,
        limits: Some([0.5, 1.2]),
        ..ContourRequest::default()
    };
    let levels_of = |figure: &Figure| -> Vec<f64> {
        let layer = figure
            .layers
            .iter()
            .find(|l| l.stat.transform == "isobands")
            .expect("the bands' layer");
        serde_json::from_value(layer.stat.parameters["levels"].clone()).unwrap()
    };
    let pretty = view(
        &v,
        SurfaceView::FilledContours,
        &ContourRequest {
            limits: Some([0.5, 1.2]),
            ..ContourRequest::default()
        },
    );
    assert_eq!(levels_of(&pretty), [0.6, 0.7, 0.8, 0.9, 1.0, 1.1]);
    let fill = pretty.fill.as_ref().expect("a fill scale");
    assert_eq!(
        serde_json::to_value(fill).unwrap()["limits"],
        serde_json::json!([0.5, 1.2])
    );
    for rule in [LevelRule::Equal(4), LevelRule::Quantile(3)] {
        let levels = levels_of(&view(
            &v,
            SurfaceView::FilledContours,
            &narrow(rule.clone()),
        ));
        assert!(!levels.is_empty(), "{rule:?}");
        assert!(
            levels.iter().all(|l| (0.5..=1.2).contains(l)),
            "{rule:?}: {levels:?}"
        );
    }
    // `equal:4` divides the clipped range [0.5, 1.2] into five steps.
    let equal = levels_of(&view(
        &v,
        SurfaceView::FilledContours,
        &narrow(LevelRule::Equal(4)),
    ));
    for (got, want) in equal.iter().zip([0.64, 0.78, 0.92, 1.06]) {
        assert!((got - want).abs() < 1e-12, "{equal:?}");
    }
    // Declared levels are not moved: one outside the limits is still refused.
    assert_eq!(
        refused(
            &v,
            SurfaceView::Contours,
            &narrow(LevelRule::Explicit(vec![1.5]))
        ),
        "the level 1.5 is outside the limits [0.5, 1.2]: it would have no colour"
    );
    // Limits that hold none of the values leave a generator no range.
    assert_eq!(
        refused(
            &v,
            SurfaceView::Contours,
            &ContourRequest {
                limits: Some([5.0, 6.0]),
                ..ContourRequest::default()
            }
        ),
        "the limits [5, 6] hold no range of the grid's values [0, 2]: a level generator needs \
         one; declare the levels"
    );
}
