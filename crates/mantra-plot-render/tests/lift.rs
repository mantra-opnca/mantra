//! Glyphs lifted onto a surface's graph (issue #361). An arrow's direction on the page is this
//! test's own display-map derivative of the row's `(u, v, w)`, projected; what the page says of
//! each glyph (drawn, partly hidden, hidden) agrees with brute-force ray casts from points along
//! its 3-D segment (or from its mark) toward the eye through every triangle of the mesh; the box
//! cuts arrows and refuses none silently; a declared bias lifts glyphs off the graph and says so.

use mantra_plot_render::{render_svg, RenderSettings, Rendered, View};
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

fn camera(azimuth: f64, elevation: f64, projection: Projection) -> Camera {
    Camera {
        azimuth_deg: azimuth,
        elevation_deg: elevation,
        roll_deg: 0.0,
        projection,
    }
}

/// A surface of `f` over `xs` x `ys`, its vertices named `i,j`.
fn surface(
    xs: &[f64],
    ys: &[f64],
    f: impl Fn(f64, f64) -> f64,
    scales: [Scale; 3],
    camera: Camera,
) -> Figure {
    let (mut id, mut cx, mut cy, mut cz) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    for (j, &b) in ys.iter().enumerate() {
        for (i, &a) in xs.iter().enumerate() {
            id.push(Some(format!("{i},{j}")));
            cx.push(a);
            cy.push(b);
            cz.push(f(a, b));
        }
    }
    let [x, y, z] = scales;
    let mut figure = Figure::new("surface", x, y);
    figure.tables.push(
        DataTable::new("g")
            .with(Column::text("id", ColumnRole::SourceRow, id))
            .with(Column::finite("x", cx))
            .with(Column::finite("y", cy))
            .with(Column::finite("z", cz)),
    );
    let mut layer = Layer::new("s", "height", SeriesRole::Distribution, Geom::Surface);
    layer.table = Some("g".into());
    layer.mapping = Mapping {
        z: Some("z".into()),
        fill: Some("z".into()),
        id: Some("id".into()),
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

/// The surface's vertex `(i, j)`: its id and data position.
fn vertex(figure: &Figure, i: usize, j: usize) -> (String, [f64; 3]) {
    let t = &figure.tables[0];
    let id = format!("{i},{j}");
    let r = (0..t.rows())
        .find(|&r| t.column("id").unwrap().values.text_at(r) == Some(id.as_str()))
        .unwrap();
    let at = |c: &str| t.column(c).unwrap().values.number_at(r).unwrap();
    (id, [at("x"), at("y"), at("z")])
}

/// Adds arrows at vertices, `(i, j, u, v, w)`, drawn `length` from their tails.
fn arrows(
    figure: &mut Figure,
    rows: &[(usize, usize, f64, f64, f64)],
    length: VectorLength,
    bias: Option<f64>,
) {
    let placed: Vec<(String, [f64; 3], [f64; 3])> = rows
        .iter()
        .map(|&(i, j, u, v, w)| {
            let (id, p) = vertex(figure, i, j);
            (id, p, [u, v, w])
        })
        .collect();
    let column = |k: usize, of: usize| -> Vec<f64> {
        placed
            .iter()
            .map(|r| if of == 0 { r.1[k] } else { r.2[k] })
            .collect()
    };
    figure.tables.push(
        DataTable::new("arrows")
            .with(Column::text(
                "id",
                ColumnRole::SourceRow,
                placed.iter().map(|r| Some(r.0.clone())).collect(),
            ))
            .with(Column::finite("x", column(0, 0)))
            .with(Column::finite("y", column(1, 0)))
            .with(Column::finite("z", column(2, 0)))
            .with(Column::finite("u", column(0, 1)))
            .with(Column::finite("v", column(1, 1)))
            .with(Column::finite("w", column(2, 1))),
    );
    let mut layer = Layer::new("vector", "tangent", SeriesRole::Estimate, Geom::Vector);
    layer.table = Some("arrows".into());
    layer.mapping = Mapping {
        z: Some("z".into()),
        u: Some("u".into()),
        v: Some("v".into()),
        w: Some("w".into()),
        id: Some("id".into()),
        ..Mapping::xy("x", "y")
    };
    layer.vector = Some(VectorSemantics {
        kind: VectorKind::PointTangent,
        sense: Sense::Signed,
        quantity: "a tangent of the graph".into(),
        objective: None,
        chart: "identity".into(),
        axes: vec!["x".into(), "y".into()],
        omitted_axes: Vec::new(),
        reference_scales: None,
        metric: None,
        restriction: Restriction::FullChart,
        representation: Representation::Tangent,
        sampled_field: false,
        approximate: None,
        magnitude: None,
        qualification: Qualification::Qualified,
        display: VectorDisplay {
            length,
            anchor: VectorAnchor::Tail,
            head: VectorHead::Arrow,
            head_px: 6.0,
            geometry: ArrowGeometry::ArrowV1,
        },
    });
    layer.graph_lift = Some(GraphLift {
        surface: "s".into(),
        height_derivative: Some("the height's change along the arrow".into()),
        bias_px: bias,
    });
    figure.layers.push(layer);
}

/// Adds marks at vertices.
fn marks(figure: &mut Figure, at: &[(usize, usize)]) {
    let placed: Vec<(String, [f64; 3])> = at.iter().map(|&(i, j)| vertex(figure, i, j)).collect();
    let column = |k: usize| placed.iter().map(|r| r.1[k]).collect::<Vec<_>>();
    figure.tables.push(
        DataTable::new("marks")
            .with(Column::text(
                "id",
                ColumnRole::SourceRow,
                placed.iter().map(|r| Some(r.0.clone())).collect(),
            ))
            .with(Column::finite("x", column(0)))
            .with(Column::finite("y", column(1)))
            .with(Column::finite("z", column(2))),
    );
    let mut layer = Layer::new(
        "failed",
        "derivative failed",
        SeriesRole::Failed,
        Geom::Point,
    );
    layer.table = Some("marks".into());
    layer.mapping = Mapping {
        z: Some("z".into()),
        id: Some("id".into()),
        ..Mapping::xy("x", "y")
    };
    layer.graph_lift = Some(GraphLift {
        surface: "s".into(),
        height_derivative: None,
        bias_px: None,
    });
    figure.layers.push(layer);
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

/// The SVG lines of one glyph's `part`.
fn parts<'a>(svg: &'a str, id: &str, part: &str) -> Vec<&'a str> {
    svg.lines()
        .filter(|l| attr(l, "data-id") == Some(id) && attr(l, "data-part") == Some(part))
        .collect()
}

/// What the page shows of the arrow `id` (`layer` `vector`).
fn outcome(rendered: &Rendered, id: &str) -> GlyphDisplay {
    outcome_in(rendered, "vector", id)
}

fn outcome_in(rendered: &Rendered, layer: &str, id: &str) -> GlyphDisplay {
    rendered
        .glyphs
        .iter()
        .find(|g| g.layer == layer && g.id.as_deref() == Some(id))
        .unwrap()
        .outcome
}

/// This test's own display map and camera.
struct Oracle {
    lo: [f64; 3],
    hi: [f64; 3],
    transform: [Transform; 3],
    reverse: [bool; 3],
    aspect: [f64; 3],
    toward: [f64; 3],
    right: [f64; 3],
    up: [f64; 3],
}

impl Oracle {
    fn of(figure: &Figure) -> Self {
        let table = &figure.tables[0];
        let scales = [&figure.x, &figure.y, figure.z.as_ref().unwrap()];
        let (mut lo, mut hi) = ([0.0; 3], [0.0; 3]);
        for (k, name) in ["x", "y", "z"].iter().enumerate() {
            let c = table.column(name).unwrap();
            let t: Vec<f64> = (0..table.rows())
                .filter_map(|r| c.values.number_at(r))
                .filter_map(|v| scales[k].transform().apply(v))
                .collect();
            lo[k] = t.iter().copied().fold(f64::INFINITY, f64::min);
            hi[k] = t.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        }
        let scene = figure.scene.as_ref().unwrap();
        let (a, e) = (
            scene.camera.azimuth_deg.to_radians(),
            scene.camera.elevation_deg.to_radians(),
        );
        let (ca, sa, ce, se) = (libm::cos(a), libm::sin(a), libm::cos(e), libm::sin(e));
        Self {
            lo,
            hi,
            transform: [0, 1, 2].map(|k| scales[k].transform()),
            reverse: [0, 1, 2].map(|k| scales[k].reversed()),
            aspect: scene.box_aspect,
            toward: [ce * ca, ce * sa, se],
            right: [-sa, ca, 0.0],
            up: [-se * ca, -se * sa, ce],
        }
    }

    fn boxed(&self, v: [f64; 3]) -> [f64; 3] {
        [0, 1, 2].map(|k| {
            let f =
                (self.transform[k].apply(v[k]).unwrap() - self.lo[k]) / (self.hi[k] - self.lo[k]);
            (if self.reverse[k] { 1.0 - f } else { f } - 0.5) * self.aspect[k]
        })
    }

    /// The derivative of the display map at `v`, applied to `d`, by central differences of
    /// [`Self::boxed`] (an independent route to the renderer's analytic one).
    fn tangent(&self, v: [f64; 3], d: [f64; 3]) -> [f64; 3] {
        let h = 1e-6;
        let at = |s: f64| self.boxed([0, 1, 2].map(|k| v[k] + s * d[k]));
        let (a, b) = (at(h), at(-h));
        [0, 1, 2].map(|k| (a[k] - b[k]) / (2.0 * h))
    }

    /// A box vector's direction on the page (y down), as a unit vector.
    fn page_direction(&self, t: [f64; 3]) -> (f64, f64) {
        let dot = |a: [f64; 3], b: [f64; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
        let (x, y) = (dot(t, self.right), -dot(t, self.up));
        let n = (x * x + y * y).sqrt();
        (x / n, y / n)
    }

    /// The mesh's triangles in box coordinates (the renderer's quad split).
    fn triangles(&self, figure: &Figure) -> Vec<[[f64; 3]; 3]> {
        let t = &figure.tables[0];
        let distinct = |c: &str| {
            let mut v: Vec<f64> = (0..t.rows())
                .filter_map(|r| t.column(c).unwrap().values.number_at(r))
                .collect();
            v.sort_by(f64::total_cmp);
            v.dedup();
            v
        };
        let (xs, ys) = (distinct("x"), distinct("y"));
        let at = |i: usize, j: usize| {
            let (_, p) = vertex(figure, i, j);
            self.boxed(p)
        };
        let mut out = Vec::new();
        for i in 0..xs.len() - 1 {
            for j in 0..ys.len() - 1 {
                let (p00, p10, p01, p11) = (at(i, j), at(i + 1, j), at(i, j + 1), at(i + 1, j + 1));
                out.push([p00, p10, p11]);
                out.push([p00, p01, p11]);
            }
        }
        out
    }
}

/// Whether the ray from `q` toward the eye (orthographic) meets a triangle (Moller-Trumbore),
/// beyond a hair's breadth of `q`.
fn blocked(q: [f64; 3], toward: [f64; 3], triangles: &[[[f64; 3]; 3]]) -> bool {
    let sub = |a: [f64; 3], b: [f64; 3]| [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
    let cross = |a: [f64; 3], b: [f64; 3]| {
        [
            a[1] * b[2] - a[2] * b[1],
            a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0],
        ]
    };
    let dot = |a: [f64; 3], b: [f64; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
    triangles.iter().any(|[a, b, c]| {
        let (e1, e2) = (sub(*b, *a), sub(*c, *a));
        let p = cross(toward, e2);
        let det = dot(e1, p);
        if det.abs() < 1e-14 {
            return false;
        }
        let s = sub(q, *a);
        let u = dot(s, p) / det;
        let qv = cross(s, e1);
        let v = dot(toward, qv) / det;
        let t = dot(e2, qv) / det;
        u > 1e-9 && v > 1e-9 && u + v < 1.0 - 1e-9 && t > 1e-6
    })
}

#[test]
fn a_lifted_tangent_is_the_display_map_s_derivative_of_its_own_components() {
    let cam = camera(30.0, 35.0, Projection::Orthographic);
    // A plane on linear axes, and on log x, reversed y and log z.
    let linear = [
        Scale::continuous("x"),
        Scale::continuous("y"),
        Scale::continuous("z"),
    ];
    let bent = [
        Scale::continuous("x").with_transform(Transform::Log10),
        Scale::continuous("y").with_reverse(true),
        Scale::continuous("z").with_transform(Transform::Log10),
    ];
    for scales in [linear, bent] {
        let xs = grid(5, 1.0, 5.0);
        let mut f = surface(
            &xs,
            &xs,
            |x, y| 2.0 * x + 3.0 * y + 1.0,
            scales,
            cam.clone(),
        );
        // (1, -2) along the plane: w = 2 u + 3 v = -4; (1, 1): w = 5.
        arrows(
            &mut f,
            &[(2, 2, 1.0, -2.0, -4.0), (1, 3, 1.0, 1.0, 5.0)],
            VectorLength::FixedLength { length_px: 40.0 },
            None,
        );
        let rendered = render(&f);
        let oracle = Oracle::of(&f);
        for (i, j, d) in [(2, 2, [1.0, -2.0, -4.0]), (1, 3, [1.0, 1.0, 5.0])] {
            let (id, p) = vertex(&f, i, j);
            // An arrow in the plane is on its triangles, painted after them: drawn whole.
            assert_eq!(outcome(&rendered, &id), GlyphDisplay::Drawn, "{id}");
            let shafts = parts(&rendered.svg, &id, "shaft");
            let head = parts(&rendered.svg, &id, "head");
            assert!(!shafts.is_empty() && head.len() == 1, "{id}");
            let start = points(shafts[0])[0];
            let apex = points(head[0])[0];
            let n = ((apex.0 - start.0).powi(2) + (apex.1 - start.1).powi(2)).sqrt();
            let drawn = ((apex.0 - start.0) / n, (apex.1 - start.1) / n);
            let expected = oracle.page_direction(oracle.tangent(p, d));
            assert!(
                (drawn.0 - expected.0).abs() < 2e-3 && (drawn.1 - expected.1).abs() < 2e-3,
                "{id}: drawn {drawn:?}, the display map's derivative gives {expected:?}"
            );
            // 40 px long in the box, so its projection's length: foreshortened, never stretched.
            let t = oracle.tangent(p, d);
            let norm = (t[0] * t[0] + t[1] * t[1] + t[2] * t[2]).sqrt();
            let dot = |a: [f64; 3], b: [f64; 3]| (a[0] * b[0] + a[1] * b[1] + a[2] * b[2]) / norm;
            let on_page = 40.0 * (dot(t, oracle.right).powi(2) + dot(t, oracle.up).powi(2)).sqrt();
            assert!(
                on_page < 40.0 && (n - on_page).abs() < 0.05,
                "{id}: {n} for {on_page}"
            );
            // The pieces follow one another along one line.
            let mut last = start;
            for line in &shafts {
                let q = points(line);
                assert!((q[0].0 - last.0).abs() < 0.02 && (q[0].1 - last.1).abs() < 0.02);
                last = q[1];
            }
        }
    }
}

#[test]
fn what_the_page_says_of_each_glyph_agrees_with_rays_cast_toward_the_eye() {
    // A hill seen low from +x: glyphs behind it are hidden, in front drawn, across it partly.
    let xs = grid(13, -2.0, 2.0);
    let hill = |x: f64, y: f64| 1.6 * libm::exp(-(x * x + y * y));
    let cam = camera(8.0, 12.0, Projection::Orthographic);
    let scales = || {
        [
            Scale::continuous("x"),
            Scale::continuous("y"),
            Scale::continuous("z"),
        ]
    };
    let mut f = surface(&xs, &xs, hill, scales(), cam);
    // Tangents of the graph: w = df along (u, v), from the function, not the mesh.
    let df = |x: f64, y: f64, u: f64, v: f64| {
        let h = hill(x, y);
        -2.0 * x * h * u - 2.0 * y * h * v
    };
    let mut rows = Vec::new();
    for i in (0..13).step_by(2) {
        for j in (0..13).step_by(3) {
            let (u, v) = if (i + j) % 2 == 0 {
                (0.0, 1.0)
            } else {
                (1.0, 0.3)
            };
            rows.push((i, j, u, v, df(xs[i], xs[j], u, v)));
        }
    }
    arrows(&mut f, &rows, VectorLength::SignedRaw { scale: 0.4 }, None);
    let mark_at = [(0, 6), (12, 6), (2, 2), (10, 9)];
    marks(&mut f, &mark_at);
    let rendered = render(&f);
    let oracle = Oracle::of(&f);
    let triangles = oracle.triangles(&f);
    let mut seen = std::collections::BTreeSet::new();
    for &(i, j, u, v, w) in &rows {
        let (id, p) = vertex(&f, i, j);
        let (tail, t) = (oracle.boxed(p), oracle.tangent(p, [u, v, w]));
        let half = [0.5, 0.6, 0.4];
        let samples: Vec<[f64; 3]> = (1..200)
            .map(|k| {
                let s = 0.4 * k as f64 / 200.0;
                [0, 1, 2].map(|c| tail[c] + s * t[c])
            })
            .filter(|q| (0..3).all(|c| q[c].abs() <= half[c]))
            .collect();
        if samples.is_empty() {
            continue;
        }
        let visible = samples
            .iter()
            .filter(|q| !blocked(**q, oracle.toward, &triangles))
            .count() as f64
            / samples.len() as f64;
        let got = outcome(&rendered, &id);
        seen.insert(got);
        match got {
            GlyphDisplay::Drawn | GlyphDisplay::Clipped => {
                assert!(visible > 0.9, "{id}: {got:?} but rays see {visible}")
            }
            GlyphDisplay::Hidden => assert!(visible < 0.1, "{id}: hidden but rays see {visible}"),
            GlyphDisplay::PartlyHidden => {
                assert!(
                    visible < 0.995,
                    "{id}: partly hidden but rays see {visible}"
                )
            }
            other => panic!("{id}: {other:?}"),
        }
        if visible > 0.995 {
            assert!(
                matches!(got, GlyphDisplay::Drawn | GlyphDisplay::Clipped),
                "{id}: {got:?}"
            );
        }
        if visible < 0.005 {
            assert_eq!(got, GlyphDisplay::Hidden, "{id}");
        }
    }
    assert!(
        seen.contains(&GlyphDisplay::Drawn)
            && seen.contains(&GlyphDisplay::Hidden)
            && seen.contains(&GlyphDisplay::PartlyHidden),
        "{seen:?}"
    );
    // Marks: behind the hill (x = -2) hidden, in front (x = 2) drawn; by rays from the vertex.
    for &(i, j) in &mark_at {
        let (id, p) = vertex(&f, i, j);
        let ray = blocked(oracle.boxed(p), oracle.toward, &triangles);
        let got = outcome_in(&rendered, "failed", &id);
        assert_eq!(
            got,
            if ray {
                GlyphDisplay::Hidden
            } else {
                GlyphDisplay::Drawn
            },
            "{id}"
        );
        assert_eq!(parts(&rendered.svg, &id, "mark").len(), 1);
    }
    assert_eq!(outcome_in(&rendered, "failed", "0,6"), GlyphDisplay::Hidden);
    assert_eq!(outcome_in(&rendered, "failed", "12,6"), GlyphDisplay::Drawn);
    // The counts, in words, per layer.
    let notes = rendered.rendered_notes.join("\n");
    assert!(
        notes.contains("vectors hidden behind the surface"),
        "{notes}"
    );
    assert!(
        notes.contains("vectors partly hidden behind the surface"),
        "{notes}"
    );
    assert!(
        notes.contains("derivative failed: 2 of 4 marks hidden behind the surface"),
        "{notes}"
    );
}

#[test]
fn the_box_cuts_an_arrow_and_one_leaving_it_at_its_tail_is_outside() {
    let xs = grid(5, 0.0, 4.0);
    let cam = camera(30.0, 35.0, Projection::Orthographic);
    let scales = [
        Scale::continuous("x"),
        Scale::continuous("y"),
        Scale::continuous("z"),
    ];
    let mut f = surface(&xs, &xs, |x, y| x + y, scales, cam);
    // From the corner (4, 4), the highest vertex, outward: nothing of it is in the box. From
    // (3, 2) toward +x, past the box's edge: cut, and drawn without a head.
    arrows(
        &mut f,
        &[
            (4, 4, 1.0, 1.0, 2.0),
            (3, 2, 1.0, 0.0, 1.0),
            (1, 1, 0.0, 0.0, 0.0),
        ],
        VectorLength::SignedRaw { scale: 2.0 },
        None,
    );
    let rendered = render(&f);
    assert_eq!(outcome(&rendered, "4,4"), GlyphDisplay::OutsideView);
    assert_eq!(outcome(&rendered, "3,2"), GlyphDisplay::Clipped);
    assert_eq!(outcome(&rendered, "1,1"), GlyphDisplay::ZeroVector);
    assert!(parts(&rendered.svg, "4,4", "shaft").is_empty());
    assert!(!parts(&rendered.svg, "3,2", "shaft").is_empty());
    assert!(parts(&rendered.svg, "3,2", "head").is_empty());
    let notes = rendered.rendered_notes.join("\n");
    for line in [
        "tangent: 1 of 3 vectors cut by the box",
        "tangent: 1 of 3 vectors outside the box",
        "tangent: 1 of 3 vectors exactly zero, with no direction to draw",
    ] {
        assert!(notes.contains(line), "{line} in {notes}");
    }
}

#[test]
fn a_declared_bias_lifts_a_tangent_out_from_under_a_convex_mesh() {
    // A bowl seen from above: a tangent lies under the chords, and is drawn hidden.
    let xs = grid(9, -1.0, 1.0);
    let bowl = |x: f64, y: f64| x * x + y * y;
    let cam = camera(40.0, 50.0, Projection::Orthographic);
    let scales = || {
        [
            Scale::continuous("x"),
            Scale::continuous("y"),
            Scale::continuous("z"),
        ]
    };
    let rows = [(6, 4, 1.0, 0.0, 2.0 * 0.5), (2, 5, 0.0, 1.0, 2.0 * 0.25)];
    let mut plain = surface(&xs, &xs, bowl, scales(), cam.clone());
    arrows(
        &mut plain,
        &rows,
        VectorLength::FixedLength { length_px: 30.0 },
        None,
    );
    let rendered = render(&plain);
    for id in ["6,4", "2,5"] {
        assert!(
            matches!(
                outcome(&rendered, id),
                GlyphDisplay::Hidden | GlyphDisplay::PartlyHidden
            ),
            "{id}: {:?}",
            outcome(&rendered, id)
        );
    }
    let mut biased = surface(&xs, &xs, bowl, scales(), cam);
    arrows(
        &mut biased,
        &rows,
        VectorLength::FixedLength { length_px: 30.0 },
        Some(12.0),
    );
    let rendered = render(&biased);
    for id in ["6,4", "2,5"] {
        assert_eq!(outcome(&rendered, id), GlyphDisplay::Drawn, "{id}");
    }
    assert!(rendered.rendered_notes.contains(
        &"tangent: drawn 12 px above the surface along its height axis, as declared: off the graph by that much".to_string()
    ), "{:?}", rendered.rendered_notes);
}

#[test]
fn the_same_figure_gives_the_same_bytes_and_from_above_its_arrows_are_2d() {
    let xs = grid(5, 0.0, 4.0);
    let cam = camera(-60.0, 30.0, Projection::Perspective { distance: 4.0 });
    let scales = || {
        [
            Scale::continuous("x"),
            Scale::continuous("y"),
            Scale::continuous("z"),
        ]
    };
    let mut f = surface(&xs, &xs, |x, y| (x - 2.0) * (y - 2.0), scales(), cam);
    arrows(
        &mut f,
        &[(1, 1, 1.0, 0.0, -1.0), (3, 2, 0.0, 1.0, 1.0)],
        VectorLength::DirectionOnly { length_px: 25.0 },
        Some(3.0),
    );
    marks(&mut f, &[(2, 2)]);
    let a = render(&f);
    let b = render(&f);
    assert_eq!(a.svg, b.svg);
    assert_eq!(a.glyphs.len(), 3);
    // Perspective draws them too.
    assert!(a
        .glyphs
        .iter()
        .all(|g| !matches!(g.outcome, GlyphDisplay::NotPlaced)));
    let top = render_svg(
        &f,
        &light(),
        &RenderSettings {
            view: View::TopDown,
            ..RenderSettings::default()
        },
    )
    .unwrap();
    assert_eq!(
        top.glyphs.len(),
        2,
        "the 2-D layer's arrows: {:?}",
        top.glyphs
    );
    assert!(top
        .rendered_notes
        .iter()
        .all(|n| !n.contains("behind the surface")));
}

#[test]
fn an_arrow_hangs_from_its_declared_anchor_one_too_short_is_zero_pixels_and_a_disc_is_filled() {
    let xs = grid(5, 0.0, 4.0);
    let cam = camera(30.0, 60.0, Projection::Orthographic);
    let scales = || {
        [
            Scale::continuous("x"),
            Scale::continuous("y"),
            Scale::continuous("z"),
        ]
    };
    // The first piece's start, on the page, of the arrow at (2, 2) hung from `anchor`.
    let start = |anchor: VectorAnchor| {
        let mut f = surface(&xs, &xs, |x, y| 0.5 * (x + y), scales(), cam.clone());
        arrows(
            &mut f,
            &[(2, 2, 1.0, 0.0, 0.5)],
            VectorLength::DirectionOnly { length_px: 40.0 },
            Some(2.0),
        );
        f.layers[1].vector.as_mut().unwrap().display.anchor = anchor;
        let rendered = render(&f);
        assert_eq!(outcome(&rendered, "2,2"), GlyphDisplay::Drawn, "{anchor:?}");
        let first = parts(&rendered.svg, "2,2", "shaft")
            .into_iter()
            .find(|l| attr(l, "data-piece") == Some("0"))
            .unwrap();
        points(first)[0]
    };
    let (tail, middle, tip) = (
        start(VectorAnchor::Tail),
        start(VectorAnchor::Middle),
        start(VectorAnchor::Tip),
    );
    // Orthographic: the middle-hung arrow starts halfway between the other two (to the SVG's
    // two decimals), which are the arrow's whole (foreshortened) length apart.
    let gap = ((tail.0 - tip.0).powi(2) + (tail.1 - tip.1).powi(2)).sqrt();
    assert!(gap > 10.0 && gap <= 40.0 + 1e-9, "{gap}");
    assert!(
        (middle.0 - 0.5 * (tail.0 + tip.0)).abs() < 0.011,
        "{tail:?} {middle:?} {tip:?}"
    );
    assert!((middle.1 - 0.5 * (tail.1 + tip.1)).abs() < 0.011);

    // An arrow drawn a millionth of its value is under a pixel: zero pixels, never drawn.
    let mut f = surface(&xs, &xs, |x, y| 0.5 * (x + y), scales(), cam.clone());
    arrows(
        &mut f,
        &[(2, 2, 1.0, 0.0, 0.5)],
        VectorLength::SignedRaw { scale: 1e-6 },
        None,
    );
    marks(&mut f, &[(1, 3)]);
    f.layers[2].role = SeriesRole::Estimate;
    let rendered = render(&f);
    assert_eq!(outcome(&rendered, "2,2"), GlyphDisplay::ZeroPixels);
    assert!(parts(&rendered.svg, "2,2", "shaft").is_empty());
    // A mark whose layer draws discs is filled.
    assert_eq!(outcome_in(&rendered, "failed", "1,3"), GlyphDisplay::Drawn);
    let mark = parts(&rendered.svg, "1,3", "mark");
    assert_eq!(mark.len(), 1);
    assert_ne!(attr(mark[0], "fill"), Some("none"), "{}", mark[0]);
}
