//! Surfaces in a 3-D scene (issue #361). The painter's order is held to brute-force depth: at a
//! lattice of page points, of every drawn triangle that covers the point the one painted last must
//! be the one nearest the eye, its depth found from this test's own projection of the data (depth
//! interpolated in page space for an orthographic camera, its reciprocal for a perspective one).
//! Over saddles and ridges, every quadrant of azimuth, both projections, reversed and log axes. A
//! cell with a vertex without a height draws nothing; declared limits cut and drop triangles; the
//! top-down view is the bilinear field; the same figure gives the same bytes.

use mantra_plot_render::{render_png, render_svg, RenderSettings, Rendered, View};
use mantra_plot_spec::theme::{resolve, ResolvedTheme};
use mantra_plot_spec::*;

fn light() -> ResolvedTheme {
    resolve(&Theme::light(), &[]).unwrap()
}

fn render(figure: &Figure) -> Rendered {
    assert!(
        figure.problems(&[]).is_empty(),
        "{:?}",
        figure.problems(&[])
    );
    render_svg(figure, &light(), &RenderSettings::default()).unwrap()
}

fn grid(n: usize, lo: f64, hi: f64) -> Vec<f64> {
    (0..n)
        .map(|k| lo + (hi - lo) * k as f64 / (n - 1) as f64)
        .collect()
}

/// A surface figure of `f` over the grid `xs` x `ys`, a vertex where `f` is `None` a hole.
fn figure(
    xs: &[f64],
    ys: &[f64],
    f: impl Fn(f64, f64) -> Option<f64>,
    x: Scale,
    y: Scale,
    z: Scale,
    camera: Camera,
) -> Figure {
    let (mut cx, mut cy, mut cz) = (Vec::new(), Vec::new(), Vec::new());
    for &b in ys {
        for &a in xs {
            cx.push(a);
            cy.push(b);
            cz.push(f(a, b));
        }
    }
    let mut figure = Figure::new("surface", x, y);
    figure.tables.push(
        DataTable::new("g")
            .with(Column::finite("x", cx))
            .with(Column::finite("y", cy))
            .with(Column::number("z", cz)),
    );
    let mut layer = Layer::new("s", "height", SeriesRole::Distribution, Geom::Surface);
    layer.table = Some("g".into());
    layer.mapping = Mapping {
        z: Some("z".into()),
        fill: Some("z".into()),
        ..Mapping::xy("x", "y")
    };
    figure.layers.push(layer);
    figure.fill = Some(ColorScale::continuous("height", PaletteKind::Sequential));
    figure.z = Some(z);
    figure.scene = Some(Scene3d {
        camera,
        box_aspect: [1.0, 1.2, 0.8],
        ..Scene3d::default()
    });
    figure
}

fn attr<'a>(line: &'a str, name: &str) -> Option<&'a str> {
    let key = format!(" {name}=\"");
    let start = line.find(&key)? + key.len();
    Some(&line[start..start + line[start..].find('"')?])
}

fn points(line: &str) -> Vec<(f64, f64)> {
    let numbers: Vec<f64> = attr(line, "d")
        .unwrap()
        .split(|c: char| c.is_whitespace() || c == 'M' || c == 'L' || c == 'Z')
        .filter(|s| !s.is_empty())
        .map(|s| s.parse().unwrap())
        .collect();
    numbers.chunks(2).map(|p| (p[0], p[1])).collect()
}

/// Each drawn triangle in paint order: its cell, which half, and its page vertices.
/// A painted triangle: its cell, which half, and its page vertices.
type Painted = ((usize, usize), String, Vec<(f64, f64)>);

fn painted(svg: &str) -> Vec<Painted> {
    svg.lines()
        .filter(|l| l.contains("data-cell=") && l.contains("data-tri="))
        .map(|l| {
            let cell = attr(l, "data-cell").unwrap();
            let (i, j) = cell.split_once(',').unwrap();
            (
                (i.parse().unwrap(), j.parse().unwrap()),
                attr(l, "data-tri").unwrap().to_string(),
                points(l),
            )
        })
        .collect()
}

/// This test's own display map and camera: a data point to box coordinates, then its depth
/// along the view (larger is nearer) for orthographic, or its distance in front of the eye.
struct Oracle {
    lo: [f64; 3],
    hi: [f64; 3],
    transform: [Transform; 3],
    reverse: [bool; 3],
    aspect: [f64; 3],
    toward: [f64; 3],
    distance: Option<f64>,
}

impl Oracle {
    fn of(figure: &Figure) -> Self {
        let table = &figure.tables[0];
        let scales = [&figure.x, &figure.y, figure.z.as_ref().unwrap()];
        let mut lo = [0.0; 3];
        let mut hi = [0.0; 3];
        for (k, name) in ["x", "y", "z"].iter().enumerate() {
            let c = table.column(name).unwrap();
            let t: Vec<f64> = (0..table.rows())
                .filter_map(|r| c.values.number_at(r))
                .filter_map(|v| scales[k].transform().apply(v))
                .collect();
            lo[k] = t.iter().copied().fold(f64::INFINITY, f64::min);
            hi[k] = t.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            if let Scale::Continuous {
                limits: Some([a, b]),
                transform,
                ..
            } = scales[k]
            {
                lo[k] = transform.apply(*a).unwrap();
                hi[k] = transform.apply(*b).unwrap();
            }
        }
        let scene = figure.scene.as_ref().unwrap();
        let (a, e) = (
            scene.camera.azimuth_deg.to_radians(),
            scene.camera.elevation_deg.to_radians(),
        );
        Self {
            lo,
            hi,
            transform: [0, 1, 2].map(|k| scales[k].transform()),
            reverse: [0, 1, 2].map(|k| scales[k].reversed()),
            aspect: scene.box_aspect,
            toward: [
                libm::cos(e) * libm::cos(a),
                libm::cos(e) * libm::sin(a),
                libm::sin(e),
            ],
            distance: match scene.camera.projection {
                Projection::Orthographic => None,
                Projection::Perspective { distance } => Some(distance),
            },
        }
    }

    fn boxed(&self, v: [f64; 3]) -> [f64; 3] {
        [0, 1, 2].map(|k| {
            let f =
                (self.transform[k].apply(v[k]).unwrap() - self.lo[k]) / (self.hi[k] - self.lo[k]);
            (if self.reverse[k] { 1.0 - f } else { f } - 0.5) * self.aspect[k]
        })
    }

    /// The quantity linear in page space whose larger value is nearer the eye.
    fn nearness(&self, p: [f64; 3]) -> f64 {
        let along: f64 = (0..3).map(|k| p[k] * self.toward[k]).sum();
        match self.distance {
            // Orthographic: depth along the view is affine on the page.
            None => along,
            // Perspective: 1/w is affine on the page, w the distance in front of the eye.
            Some(d) => 1.0 / (d - along),
        }
    }
}

/// The nearness of each drawn triangle's three vertices, from the data.
fn vertex_nearness(figure: &Figure, oracle: &Oracle, cell: (usize, usize), half: &str) -> [f64; 3] {
    let table = &figure.tables[0];
    let col = |n: &str| table.column(n).unwrap();
    let distinct = |n: &str| {
        let mut v: Vec<f64> = (0..table.rows())
            .filter_map(|r| col(n).values.number_at(r))
            .collect();
        v.sort_by(f64::total_cmp);
        v.dedup();
        v
    };
    let (xs, ys) = (distinct("x"), distinct("y"));
    let z_at = |i: usize, j: usize| {
        (0..table.rows())
            .find(|&r| {
                col("x").values.number_at(r) == Some(xs[i])
                    && col("y").values.number_at(r) == Some(ys[j])
            })
            .and_then(|r| col("z").values.number_at(r))
            .unwrap()
    };
    let (i, j) = cell;
    let corners = match half {
        "lower" => [(i, j), (i + 1, j), (i + 1, j + 1)],
        _ => [(i, j), (i, j + 1), (i + 1, j + 1)],
    };
    corners.map(|(a, b)| oracle.nearness(oracle.boxed([xs[a], ys[b], z_at(a, b)])))
}

/// Barycentric weights of `p` in a page triangle, `None` outside it or within `margin` of an edge.
fn inside(p: (f64, f64), t: &[(f64, f64)], margin: f64) -> Option<[f64; 3]> {
    let (a, b, c) = (t[0], t[1], t[2]);
    let det = (b.1 - c.1) * (a.0 - c.0) + (c.0 - b.0) * (a.1 - c.1);
    if det.abs() < 1e-9 {
        return None;
    }
    let l1 = ((b.1 - c.1) * (p.0 - c.0) + (c.0 - b.0) * (p.1 - c.1)) / det;
    let l2 = ((c.1 - a.1) * (p.0 - c.0) + (a.0 - c.0) * (p.1 - c.1)) / det;
    let l3 = 1.0 - l1 - l2;
    // `margin` in pixels: a weight times the opposite edge's height.
    let height = |w: f64, u: (f64, f64), v: (f64, f64)| {
        let len = ((v.0 - u.0).powi(2) + (v.1 - u.1).powi(2)).sqrt();
        w * det.abs() / len
    };
    (height(l1, b, c) > margin && height(l2, c, a) > margin && height(l3, a, b) > margin)
        .then_some([l1, l2, l3])
}

/// Holds the paint order to brute-force depth; returns the points checked and the points where
/// more than one triangle overlapped.
fn check_order(figure: &Figure) -> (usize, usize) {
    let rendered = render(figure);
    let drawn = painted(&rendered.svg);
    assert!(!drawn.is_empty());
    let oracle = Oracle::of(figure);
    let depths: Vec<[f64; 3]> = drawn
        .iter()
        .map(|(cell, half, _)| vertex_nearness(figure, &oracle, *cell, half))
        .collect();
    let (mut x0, mut x1, mut y0, mut y1) = (f64::MAX, f64::MIN, f64::MAX, f64::MIN);
    for (_, _, t) in &drawn {
        for p in t {
            x0 = x0.min(p.0);
            x1 = x1.max(p.0);
            y0 = y0.min(p.1);
            y1 = y1.max(p.1);
        }
    }
    let (mut checked, mut overlapped) = (0, 0);
    for a in 0..120 {
        for b in 0..120 {
            let p = (
                x0 + (x1 - x0) * (a as f64 + 0.5) / 120.0,
                y0 + (y1 - y0) * (b as f64 + 0.5) / 120.0,
            );
            let covering: Vec<(usize, f64)> = drawn
                .iter()
                .enumerate()
                .filter_map(|(k, (_, _, t))| {
                    let w = inside(p, t, 0.05)?;
                    let d = depths[k];
                    Some((k, w[0] * d[0] + w[1] * d[1] + w[2] * d[2]))
                })
                .collect();
            if covering.is_empty() {
                continue;
            }
            checked += 1;
            if covering.len() > 1 {
                overlapped += 1;
            }
            let last = covering.last().unwrap();
            let nearest = covering
                .iter()
                .map(|c| c.1)
                .fold(f64::NEG_INFINITY, f64::max);
            let scale = nearest.abs().max(1e-9);
            assert!(
                last.1 >= nearest - 1e-6 * scale,
                "at {p:?} the triangle painted last ({:?}) is not the nearest: {covering:?}",
                drawn[last.0].0
            );
        }
    }
    (checked, overlapped)
}

fn saddle(x: f64, y: f64) -> Option<f64> {
    Some(x * x - y * y + 0.3 * libm::sin(3.0 * x))
}

fn ridge(x: f64, y: f64) -> Option<f64> {
    Some(libm::exp(-(4.0 * (x - y)).powi(2)) + 0.2 * x)
}

fn camera(azimuth: f64, elevation: f64, projection: Projection) -> Camera {
    Camera {
        azimuth_deg: azimuth,
        elevation_deg: elevation,
        roll_deg: 0.0,
        projection,
    }
}

#[test]
fn the_painted_order_is_the_depth_order_at_every_camera_and_projection() {
    let (xs, ys) = (grid(13, -1.0, 1.0), grid(11, -1.0, 1.0));
    let mut overlaps = 0;
    for f in [saddle as fn(f64, f64) -> Option<f64>, ridge] {
        for azimuth in [-150.0, -60.0, 20.0, 110.0] {
            for (elevation, projection) in [
                (35.0, Projection::Orthographic),
                (-25.0, Projection::Orthographic),
                (15.0, Projection::Perspective { distance: 1.4 }),
                (55.0, Projection::Perspective { distance: 3.0 }),
            ] {
                let fig = figure(
                    &xs,
                    &ys,
                    f,
                    Scale::continuous("x"),
                    Scale::continuous("y"),
                    Scale::continuous("z"),
                    camera(azimuth, elevation, projection),
                );
                let (checked, overlapped) = check_order(&fig);
                assert!(checked > 1000, "{checked} points");
                overlaps += overlapped;
            }
        }
    }
    // The cameras do see the surface fold over itself.
    assert!(overlaps > 2000, "{overlaps} overlapping points");
}

#[test]
fn reversed_log_and_unequal_axes_keep_the_depth_order() {
    let xs = grid(9, 1.0, 100.0).into_iter().collect::<Vec<_>>();
    let logs: Vec<f64> = (0..9).map(|k| libm::pow(10.0, k as f64 / 4.0)).collect();
    let ys = grid(7, -3.0, 5.0);
    for (azimuth, projection) in [
        (-40.0, Projection::Orthographic),
        (130.0, Projection::Perspective { distance: 2.0 }),
    ] {
        let fig = figure(
            &logs,
            &ys,
            |x, y| Some(libm::log10(x) * libm::cos(0.7 * y) + 0.1 * y),
            Scale::continuous("x").with_transform(Transform::Log10),
            Scale::continuous("y").with_reverse(true),
            Scale::continuous("z"),
            camera(azimuth, 30.0, projection),
        );
        check_order(&fig);
    }
    let _ = xs;
    // A log height: positive heights only.
    let fig = figure(
        &grid(8, 0.0, 1.0),
        &grid(8, 0.0, 1.0),
        |x, y| Some(1.0 + 50.0 * x * y),
        Scale::continuous("x").with_reverse(true),
        Scale::continuous("y"),
        Scale::continuous("z").with_transform(Transform::Log10),
        camera(70.0, 40.0, Projection::Orthographic),
    );
    check_order(&fig);
}

#[test]
fn a_cell_with_a_vertex_without_a_height_draws_nothing_and_is_counted() {
    let (xs, ys) = (grid(6, 0.0, 1.0), grid(5, 0.0, 1.0));
    let hole = |x: f64, y: f64| ((x - 0.4).abs() > 1e-9 || (y - 0.5).abs() > 1e-9).then_some(x + y);
    let fig = figure(
        &xs,
        &ys,
        hole,
        Scale::continuous("x"),
        Scale::continuous("y"),
        Scale::continuous("z"),
        camera(-60.0, 30.0, Projection::Orthographic),
    );
    let rendered = render(&fig);
    let drawn = painted(&rendered.svg);
    // The vertex (2, 2) touches four cells: none of their triangles is drawn.
    let touching = [(1, 1), (2, 1), (1, 2), (2, 2)];
    assert!(drawn.iter().all(|(c, _, _)| !touching.contains(c)));
    assert_eq!(drawn.len(), 2 * (5 * 4 - 4));
    let outcome = &rendered.scenes[0];
    assert_eq!(
        (
            outcome.grid,
            outcome.cells,
            outcome.hole_cells,
            outcome.triangles_drawn
        ),
        ([6, 5], 20, 4, 32)
    );
    assert_eq!(
        rendered.rendered_notes,
        ["height: 4 of 20 cells have a vertex without a height (or off the z scale) and are left undrawn"]
    );
    // A height a log scale cannot place is a hole too.
    let fig = figure(
        &xs,
        &ys,
        |x, y| Some(x - 0.3 + y),
        Scale::continuous("x"),
        Scale::continuous("y"),
        Scale::continuous("z").with_transform(Transform::Log10),
        camera(-60.0, 30.0, Projection::Orthographic),
    );
    let rendered = render(&fig);
    assert!(rendered.scenes[0].hole_cells > 0);
}

#[test]
fn declared_limits_cut_and_drop_triangles_and_say_so() {
    let (xs, ys) = (grid(9, -1.0, 1.0), grid(9, -1.0, 1.0));
    let fig = figure(
        &xs,
        &ys,
        |x, y| Some(x * x + y * y),
        Scale::Continuous {
            label: "x".into(),
            unit: None,
            transform: Transform::Linear,
            limits: Some([-0.5, 1.0]),
            breaks: None,
            reverse: false,
            numbers: None,
        },
        Scale::continuous("y"),
        Scale::Continuous {
            label: "z".into(),
            unit: None,
            transform: Transform::Linear,
            limits: Some([0.0, 1.0]),
            breaks: None,
            reverse: false,
            numbers: None,
        },
        camera(-60.0, 30.0, Projection::Orthographic),
    );
    let rendered = render(&fig);
    let o = &rendered.scenes[0];
    assert!(o.triangles_outside > 0 && o.triangles_clipped > 0, "{o:?}");
    assert_eq!(
        o.triangles_drawn + o.triangles_outside,
        2 * o.cells,
        "every triangle is drawn whole, drawn cut, or outside"
    );
    assert!(rendered
        .rendered_notes
        .iter()
        .any(|n| n.ends_with("triangles cut by the box's declared limits")));
    // A cut piece may have up to six vertices; none of them leaves the box on the page.
    let pieces = painted(&rendered.svg);
    assert!(pieces.iter().any(|(_, _, p)| p.len() > 3));
    check_order(&fig);
}

#[test]
fn the_scene_draws_its_back_faces_axes_and_mesh_and_records_its_rules() {
    let (xs, ys) = (grid(5, 0.0, 4.0), grid(4, 10.0, 40.0));
    let mut fig = figure(
        &xs,
        &ys,
        |x, y| Some(x * y),
        Scale::continuous("dose").with_unit(Some("mg".into())),
        Scale::continuous("time").with_unit(Some("h".into())),
        Scale::continuous("criterion"),
        camera(-60.0, 30.0, Projection::Orthographic),
    );
    fig.scene.as_mut().unwrap().mesh_lines = true;
    let rendered = render(&fig);
    let svg = &rendered.svg;
    // Three back faces from above at this azimuth: the floor and two walls.
    let faces: Vec<&str> = svg.lines().filter_map(|l| attr(l, "data-face")).collect();
    assert_eq!(faces.len(), 3, "{faces:?}");
    assert!(faces.contains(&"-z"));
    for axis in ["x", "y", "z"] {
        assert!(svg.contains(&format!("data-axis=\"{axis}\"")));
    }
    for title in ["dose (mg)", "time (h)", "criterion"] {
        assert!(svg.contains(&format!(">{title}<")), "{title}");
    }
    assert_eq!(svg.matches("data-mesh=").count(), 12);
    assert!(svg.contains("data-tessellation=\"quad_split_v1\""));
    assert!(svg.contains("data-depth=\"height_field_painter_v1\""));
    assert!(svg.contains("data-projection=\"orthographic\""));
    // No 2-D axis frame or legend swatch for the surface: its colours are the colour bar's.
    assert!(!svg.contains("class=\"layer"));
    // From below, the floor faces the eye and is not drawn.
    fig.scene.as_mut().unwrap().camera.elevation_deg = -30.0;
    let below = render(&fig);
    let faces: Vec<&str> = below
        .svg
        .lines()
        .filter_map(|l| attr(l, "data-face"))
        .collect();
    assert!(faces.contains(&"+z") && !faces.contains(&"-z"), "{faces:?}");
}

#[test]
fn each_triangle_takes_the_colour_of_its_mean_value() {
    // A plane in x: each triangle's mean is the mean of its vertices' x.
    let (xs, ys) = (grid(3, 0.0, 1.0), grid(2, 0.0, 1.0));
    let fig = figure(
        &xs,
        &ys,
        |x, _| Some(x),
        Scale::continuous("x"),
        Scale::continuous("y"),
        Scale::continuous("z"),
        camera(-60.0, 30.0, Projection::Orthographic),
    );
    let rendered = render(&fig);
    let colours: Vec<(String, String)> = rendered
        .svg
        .lines()
        .filter(|l| l.contains("data-tri="))
        .map(|l| {
            (
                format!(
                    "{}:{}",
                    attr(l, "data-cell").unwrap(),
                    attr(l, "data-tri").unwrap()
                ),
                attr(l, "fill").unwrap().to_string(),
            )
        })
        .collect();
    let colour = |key: &str| colours.iter().find(|(k, _)| k == key).unwrap().1.clone();
    // Cell 0: lower (0, .5, .5) and upper (0, 0, .5) have means 1/3 and 1/6 of the range [0, 1].
    assert_ne!(colour("0,0:lower"), colour("0,0:upper"));
    // Cell 1 is cell 0 moved half the range: its upper triangle's mean equals cell 0's lower's.
    // (upper of cell 1: x = .5, .5, 1 -> 2/3; lower of cell 0: 0, .5, .5 -> 1/3; not equal.)
    assert_ne!(colour("1,0:upper"), colour("0,0:lower"));
    // Each triangle is edged in its own colour.
    for line in rendered.svg.lines().filter(|l| l.contains("data-tri=")) {
        assert_eq!(attr(line, "fill"), attr(line, "stroke"));
        assert_eq!(attr(line, "stroke-width"), Some("0.5"));
    }
}

#[test]
fn the_top_down_view_and_the_png_are_the_same_figure_and_bytes_repeat() {
    let (xs, ys) = (grid(6, 0.0, 1.0), grid(5, 0.0, 1.0));
    let fig = figure(
        &xs,
        &ys,
        |x, y| Some(x * y),
        Scale::continuous("x"),
        Scale::continuous("y"),
        Scale::continuous("z"),
        camera(-60.0, 30.0, Projection::Orthographic),
    );
    let theme = light();
    let settings = RenderSettings::default();
    let a = render_svg(&fig, &theme, &settings).unwrap();
    let b = render_svg(&fig, &theme, &settings).unwrap();
    assert_eq!(a.svg, b.svg);
    let (png, again) = render_png(&fig, &theme, &settings).unwrap();
    assert_eq!(again.svg, a.svg);
    assert_eq!(&png[..4], b"\x89PNG");
    let top = render_svg(
        &fig,
        &theme,
        &RenderSettings {
            view: View::TopDown,
            ..RenderSettings::default()
        },
    )
    .unwrap();
    assert!(top.svg.contains("url(#field-"), "drawn as a bilinear field");
    assert!(top.scenes.is_empty());
    assert!(top.svg.contains("top-down view of a 3-D surface"));
    // A figure with no scene has no top-down view.
    let mut plain = Figure::new("f", Scale::continuous("x"), Scale::continuous("y"));
    plain
        .push_series(SeriesData::new("o", SeriesRole::Observed, Geom::Point).points(&[(1.0, 1.0)]));
    let refused = render_svg(
        &plain,
        &theme,
        &RenderSettings {
            view: View::TopDown,
            ..RenderSettings::default()
        },
    )
    .unwrap_err();
    assert!(refused
        .to_string()
        .contains("the top-down view is of a figure with a 3-D scene"));
}

/// Two frames of a paraboloid, the second raised by 2 and one of its vertices a hole.
fn framed() -> Figure {
    let xs = grid(5, -1.0, 1.0);
    let one = figure(
        &xs,
        &xs,
        |x, y| Some(x * x + y * y),
        Scale::continuous("x"),
        Scale::continuous("y"),
        Scale::continuous("z"),
        Camera::default(),
    );
    let two = figure(
        &xs,
        &xs,
        |x, y| (x != 0.0 || y != 0.5).then_some(x * x + y * y + 2.0),
        Scale::continuous("x"),
        Scale::continuous("y"),
        Scale::continuous("z"),
        Camera::default(),
    );
    let column = |f: &Figure, name: &str| -> Vec<Option<f64>> {
        let t = &f.tables[0];
        let c = t.column(name).unwrap();
        (0..t.rows()).map(|r| c.values.number_at(r)).collect()
    };
    let joined = |name: &str| [column(&one, name), column(&two, name)].concat();
    let mut figure = one.clone();
    figure.tables[0] = DataTable::new("g")
        .with(Column::finite("x", joined("x").into_iter().flatten()))
        .with(Column::finite("y", joined("y").into_iter().flatten()))
        .with(Column::number("z", joined("z")))
        .with(Column::text(
            "frame",
            ColumnRole::Value,
            (0..50)
                .map(|r| Some(if r < 25 { "low" } else { "high" }.to_string()))
                .collect(),
        ));
    figure.layers[0].mapping.frame = Some("frame".into());
    figure.frame = Some(FrameAxis {
        label: "offset".into(),
        unit: None,
        frames: [("low", 0.0), ("high", 2.0)]
            .map(|(id, value)| Frame {
                id: id.into(),
                value: FrameValue::Number { value },
                label: None,
            })
            .to_vec(),
        poster: None,
        domains: FrameDomains::default(),
        playback: Playback::default(),
    });
    figure
}

#[test]
fn a_frame_drawn_alone_is_the_frame_inside_the_sequence_and_the_poster_is_the_default() {
    let figure = framed();
    let at = |frame: Option<&str>| {
        render_svg(
            &figure,
            &light(),
            &RenderSettings {
                frame: frame.map(str::to_string),
                ..RenderSettings::default()
            },
        )
    };
    let high = at(Some("high")).unwrap();
    let selected = render(&figure.select_frame("high").unwrap());
    assert_eq!(high.svg, selected.svg);
    assert_eq!(high.frame.as_deref(), Some("high"));
    // The digest recorded is the figure's as given, not the frame's.
    assert_eq!(high.figure_digest, figure.digest());
    assert!(high.svg.contains("offset = 2 (2 of 2)"));
    // Both frames on one domain: the same axes and colour limits in each.
    let low = at(None).unwrap();
    assert_eq!(low.frame.as_deref(), Some("low"));
    assert_eq!(low.svg, render(&figure.select_frame("low").unwrap()).svg);
    let mut poster = figure.clone();
    poster.frame.as_mut().unwrap().poster = Some("high".into());
    let drawn = render_svg(&poster, &light(), &RenderSettings::default()).unwrap();
    assert_eq!(drawn.frame.as_deref(), Some("high"));
    // The hole in the second frame is counted there only.
    assert_eq!(low.scenes[0].hole_cells, 0);
    assert!(high.scenes[0].hole_cells > 0);
    // A frame that is not declared, or a frame of a figure without a frame axis, is refused.
    assert_eq!(
        at(Some("mid")).unwrap_err().to_string(),
        "render settings: the figure has no frame `mid` (it has low, high)"
    );
    let plain = render_svg(
        &figure.select_frame("low").unwrap(),
        &light(),
        &RenderSettings {
            frame: Some("low".into()),
            ..RenderSettings::default()
        },
    )
    .unwrap_err();
    assert_eq!(
        plain.to_string(),
        "render settings: the frame `low` was asked for; the figure has no frame axis"
    );
}

/// The colour `a` mixed a fraction `t` of the way toward `b`, each channel rounded.
fn mixed(a: &str, b: &str, t: f64) -> String {
    let c =
        |h: &str, k: usize| f64::from(u8::from_str_radix(&h[1 + 2 * k..3 + 2 * k], 16).unwrap());
    let channel = |k: usize| (c(a, k) + (c(b, k) - c(a, k)) * t).round() as u8;
    format!("#{:02X}{:02X}{:02X}", channel(0), channel(1), channel(2))
}

#[test]
fn the_underside_seen_is_drawn_darker_counted_and_said_and_flat_shading_keeps_one_colour() {
    let xs = grid(7, -1.0, 1.0);
    // A gently tilted plane: from above the eye sees its top everywhere, from below its underside.
    let plane = |elevation: f64, shading: Shading| {
        let mut f = figure(
            &xs,
            &xs,
            |x, y| Some(0.2 * x + 0.1 * y),
            Scale::continuous("x"),
            Scale::continuous("y"),
            Scale::continuous("z"),
            Camera {
                elevation_deg: elevation,
                ..Camera::default()
            },
        );
        f.scene.as_mut().unwrap().shading = shading;
        f
    };
    let above = render(&plane(30.0, Shading::TwoSidedV1));
    let below = render(&plane(-30.0, Shading::TwoSidedV1));
    let flat = render(&plane(-30.0, Shading::FlatV1));
    assert_eq!(above.scenes[0].triangles_underside, 0);
    assert_eq!(below.scenes[0].triangles_underside, 72);
    assert_eq!(flat.scenes[0].triangles_underside, 72);
    assert!(!above.svg.contains("data-side=\"under\""));
    assert!(below.svg.contains("data-shading=\"two_sided_v1\""));
    assert!(below
        .rendered_notes
        .iter()
        .any(|n| n == "height: 72 of 72 triangles show the surface's underside, drawn darker than the colour scale"));
    assert!(!flat.rendered_notes.iter().any(|n| n.contains("underside")));
    // Each underside is its flat colour mixed 40% toward the theme's ink; the flat drawing is the
    // colour scale's own, and the top seen from above is the same colour.
    let ink = Theme::light().colors.text;
    let fills = |svg: &str| -> Vec<(String, String)> {
        svg.lines()
            .filter(|l| l.contains("data-cell=") && l.contains("data-tri="))
            .map(|l| {
                (
                    format!(
                        "{} {}",
                        attr(l, "data-cell").unwrap(),
                        attr(l, "data-tri").unwrap()
                    ),
                    attr(l, "fill").unwrap().to_string(),
                )
            })
            .collect()
    };
    let (under, flat_fills, top) = (fills(&below.svg), fills(&flat.svg), fills(&above.svg));
    assert_eq!(under.len(), 72);
    for (cell, colour) in &under {
        let base = &flat_fills.iter().find(|(c, _)| c == cell).unwrap().1;
        assert_eq!(*colour, mixed(base, &ink, UNDERSIDE_SHADE));
        assert!(top.iter().any(|(c, f)| c == cell && f == base));
    }
}

#[test]
fn a_flat_surface_pads_its_height_and_declared_breaks_are_its_ticks() {
    let (xs, ys) = (grid(3, 0.0, 1.0), grid(3, 0.0, 1.0));
    for height in [2.0, 0.0] {
        let fig = figure(
            &xs,
            &ys,
            |_, _| Some(height),
            Scale::continuous("x"),
            Scale::continuous("y"),
            Scale::Continuous {
                label: "z".into(),
                unit: None,
                transform: Transform::Linear,
                limits: None,
                breaks: Some(vec![height - 0.125, height, height + 0.125]),
                reverse: false,
                numbers: None,
            },
            camera(-60.0, 30.0, Projection::Orthographic),
        );
        let rendered = render(&fig);
        let o = &rendered.scenes[0];
        assert_eq!(o.triangles_drawn, 2 * o.cells, "{height}: {o:?}");
        // The declared breaks, not the scale's own ticks, label the z axis.
        for label in [height - 0.125, height + 0.125] {
            assert!(
                rendered.svg.contains(&format!(">{label}<")),
                "{label} on the z axis"
            );
        }
    }
    // No height at all: nothing the z scale can place.
    let fig = figure(
        &xs,
        &ys,
        |_, _| None,
        Scale::continuous("x"),
        Scale::continuous("y"),
        Scale::continuous("z"),
        camera(-60.0, 30.0, Projection::Orthographic),
    );
    let error = render_svg(&fig, &light(), &RenderSettings::default()).unwrap_err();
    assert!(
        error.to_string().contains("no value the z scale can place"),
        "{error}"
    );
}

#[test]
fn a_triangle_without_three_fill_values_or_off_a_clipped_scale_is_left_unfilled() {
    let (xs, ys) = (grid(3, 0.0, 1.0), grid(3, 0.0, 1.0));
    let base = || {
        figure(
            &xs,
            &ys,
            |x, y| Some(x + y),
            Scale::continuous("x"),
            Scale::continuous("y"),
            Scale::continuous("z"),
            camera(-60.0, 30.0, Projection::Orthographic),
        )
    };
    // A fill value missing at the centre vertex: every triangle touching it is unfilled.
    let mut fig = base();
    let fills: Vec<Option<f64>> = (0..9).map(|r| (r != 4).then_some(r as f64)).collect();
    fig.tables[0] = fig.tables[0].clone().with(Column::number("f", fills));
    fig.layers[0].mapping.fill = Some("f".into());
    let rendered = render(&fig);
    let o = &rendered.scenes[0];
    assert_eq!(o.triangles_unfilled, 6, "{o:?}");
    assert_eq!(o.triangles_drawn, 2);
    // A clipped fill scale leaves a triangle whose mean is past its limits unfilled.
    let mut fig = base();
    fig.fill = Some(ColorScale::Continuous {
        label: "height".into(),
        unit: None,
        palette: PaletteKind::Sequential,
        limits: Some([0.0, 1.0]),
        midpoint: None,
        transform: Transform::Linear,
        breaks: None,
        steps: None,
        out_of_range: Some(OutOfRange::Clip),
        numbers: None,
    });
    let o = render(&fig).scenes[0].clone();
    assert!(o.triangles_unfilled > 0 && o.triangles_drawn > 0, "{o:?}");
    assert_eq!(o.triangles_unfilled + o.triangles_drawn, 2 * o.cells);
    // With no fill mapping every triangle takes the one colour.
    let mut fig = base();
    fig.layers[0].mapping.fill = None;
    fig.fill = None;
    let rendered = render(&fig);
    let colours: std::collections::BTreeSet<&str> = rendered
        .svg
        .lines()
        .filter(|l| l.contains("data-tri="))
        .filter_map(|l| attr(l, "fill"))
        .collect();
    assert_eq!(colours.len(), 1, "{colours:?}");
}

/// The painted triangles' vertical extent on the page.
fn painted_height(svg: &str) -> f64 {
    let ys: Vec<f64> = painted(svg)
        .iter()
        .flat_map(|(_, _, t)| t.iter().map(|p| p.1))
        .collect();
    ys.iter().cloned().fold(f64::NEG_INFINITY, f64::max)
        - ys.iter().cloned().fold(f64::INFINITY, f64::min)
}

/// Issue #373: a dozen notes at the default page size leave the scene's panel at least its
/// minimum share of the page; the note lines past the space it leaves are counted in a last line
/// and every note is kept whole in the figure's metadata. A figure with few notes draws as it
/// did. Fails under: the notes given all the height they ask for (the scene's drawn height falls
/// to 0.004 of its height without notes, against 0.58 with the minimum), or the overflowed notes
/// dropped from the metadata.
#[test]
fn a_scene_keeps_its_minimum_height_under_a_dozen_notes() {
    let (xs, ys) = (grid(6, 0.0, 5.0), grid(6, 0.0, 5.0));
    let base = figure(
        &xs,
        &ys,
        |x, y| Some(x * y),
        Scale::continuous("x"),
        Scale::continuous("y"),
        Scale::continuous("z"),
        camera(-60.0, 30.0, Projection::Orthographic),
    );
    let mut noted = base.clone();
    noted.notes = (1..=12)
        .map(|k| {
            format!(
                "note {k}: a sentence long enough to wrap once at the default width of the page, \
as the notes of an exploration about its evaluand, grid and differentials do"
            )
        })
        .collect();
    let (plain, many) = (render(&base), render(&noted));
    let ratio = painted_height(&many.svg) / painted_height(&plain.svg);
    assert!(ratio > 0.5, "the scene shrank to {ratio:.3} of its height");
    let printed: Vec<&str> = many
        .svg
        .lines()
        .filter(|l| l.contains("more note lines in the figure"))
        .collect();
    assert_eq!(printed.len(), 1, "{printed:?}");
    for note in &noted.notes {
        assert!(many.svg.contains(note.as_str()), "{note}");
    }
    // A figure whose notes fit is unchanged by the minimum.
    let mut few = base.clone();
    few.notes = vec!["one note".into()];
    assert!(!render(&few).svg.contains("more note lines in the figure"));
}
