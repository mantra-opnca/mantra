//! A frame axis (issue #361): the scene drawn once per declared frame, exactly the rows each
//! frame's column names. One frame selected alone carries the union of every frame's domains as
//! its limits (so a frame drawn alone is the frame inside the sequence), the ticker as its first
//! note, and a disclosure where a domain is rescaled per frame on request; every ambiguous,
//! mismatched or undeclared frame is refused by the field it is in.

use mantra_plot_spec::*;

/// Three frames of a 3 x 2 grid of heights `k (x + y)`, frame `k`'s heights scaled by `k`.
fn frames() -> Figure {
    let (mut xs, mut ys, mut zs, mut ids) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    for k in 1..=3 {
        for y in [0.0, 1.0] {
            for x in [0.0, 1.0, 2.0] {
                xs.push(x);
                ys.push(y);
                zs.push(Some(k as f64 * (x + y)));
                ids.push(Some(format!("k{k}")));
            }
        }
    }
    let mut figure = Figure::new("frames", Scale::continuous("x"), Scale::continuous("y"));
    figure.tables.push(
        DataTable::new("g")
            .with(Column::finite("x", xs))
            .with(Column::finite("y", ys))
            .with(Column::number("z", zs))
            .with(Column::text("frame", ColumnRole::Value, ids)),
    );
    let mut layer = Layer::new("s", "height", SeriesRole::Distribution, Geom::Surface);
    layer.table = Some("g".into());
    layer.mapping = Mapping {
        z: Some("z".into()),
        fill: Some("z".into()),
        frame: Some("frame".into()),
        ..Mapping::xy("x", "y")
    };
    figure.layers.push(layer);
    figure.fill = Some(ColorScale::continuous("height", PaletteKind::Sequential));
    figure.z = Some(Scale::continuous("height"));
    figure.scene = Some(Scene3d::default());
    figure.frame = Some(FrameAxis {
        label: "clearance".into(),
        unit: Some("L/h".into()),
        frames: (1..=3)
            .map(|k| Frame {
                id: format!("k{k}"),
                value: FrameValue::Number {
                    value: 1.5 * k as f64,
                },
                label: None,
            })
            .collect(),
        poster: None,
        domains: FrameDomains::default(),
        playback: Playback::default(),
    });
    figure
}

fn messages(figure: &Figure) -> Vec<String> {
    figure
        .problems(&[])
        .iter()
        .map(ToString::to_string)
        .collect()
}

fn axis(figure: &mut Figure) -> &mut FrameAxis {
    figure.frame.as_mut().unwrap()
}

fn numbers(figure: &Figure, column: &str) -> Vec<Option<f64>> {
    let c = figure.tables[0].column(column).unwrap();
    (0..figure.tables[0].rows())
        .map(|r| c.values.number_at(r))
        .collect()
}

#[test]
fn a_frame_axis_round_trips_and_a_figure_without_one_writes_none() {
    let mut f = frames();
    axis(&mut f).poster = Some("k2".into());
    axis(&mut f).domains.color = DomainPolicy::PerFrame;
    axis(&mut f).playback = Playback {
        interval_ms: 400,
        repeat: true,
    };
    assert_eq!(messages(&f), Vec::<String>::new());
    let bytes = to_json(&f);
    assert_eq!(read_figure(&bytes, &[]).unwrap(), f);
    let text = String::from_utf8(bytes).unwrap();
    for word in [
        "\"label\": \"clearance\"",
        "\"poster\": \"k2\"",
        "\"color\": \"per_frame\"",
        "\"repeat\": true",
        "\"frame\": \"frame\"",
    ] {
        assert!(text.contains(word), "{word}");
    }
    assert_eq!(f.frame_ids(), ["k1", "k2", "k3"]);
    let text = String::from_utf8(to_json(&frames())).unwrap();
    assert!(!text.contains("domains") && !text.contains("poster"));
    let mut plain = frames();
    plain.frame = None;
    plain.layers[0].mapping.frame = None;
    assert!(plain.frame_ids().is_empty());
}

#[test]
fn a_frame_drawn_alone_carries_every_frame_s_domains_and_its_ticker() {
    let f = frames();
    let second = f.select_frame("k2").unwrap();
    assert_eq!(second.problems(&[]), Vec::new());
    assert!(second.frame.is_none());
    assert!(second.layers[0].mapping.frame.is_none());
    // The rows of frame k2 only.
    assert_eq!(
        numbers(&second, "z"),
        [0.0, 2.0, 4.0, 2.0, 4.0, 6.0].map(Some)
    );
    // The union over every frame, as limits: x 0..2, y 0..1, z and colour 0..9.
    let limits = |s: &Scale| match s {
        Scale::Continuous { limits, .. } => *limits,
        Scale::Discrete { .. } => None,
    };
    assert_eq!(limits(&second.x), Some([0.0, 2.0]));
    assert_eq!(limits(&second.y), Some([0.0, 1.0]));
    assert_eq!(limits(second.z.as_ref().unwrap()), Some([0.0, 9.0]));
    assert!(matches!(
        second.fill,
        Some(ColorScale::Continuous {
            limits: Some([0.0, 9.0]),
            ..
        })
    ));
    assert_eq!(second.notes[0], "clearance = 3 L/h (2 of 3)");
    // Each frame's digest is its own; a frame is selected the same way every time.
    let digests = f.frame_digests();
    assert_eq!(digests.len(), 3);
    assert_eq!(digests[1], ("k2".to_string(), second.digest()));
    assert_ne!(digests[0].1, digests[1].1);
    // A label replaces the value and unit in the ticker.
    let mut labelled = frames();
    axis(&mut labelled).frames[0].label = Some("low clearance".into());
    assert_eq!(
        labelled.select_frame("k1").unwrap().notes[0],
        "clearance = low clearance (1 of 3)"
    );
    assert_eq!(
        f.select_frame("k9").unwrap_err(),
        "the figure has no frame `k9` (it has k1, k2, k3)"
    );
}

#[test]
fn a_per_frame_domain_is_the_frame_s_own_and_said_on_it() {
    let mut f = frames();
    axis(&mut f).domains = FrameDomains {
        axes: DomainPolicy::PerFrame,
        color: DomainPolicy::PerFrame,
    };
    let second = f.select_frame("k2").unwrap();
    assert!(matches!(
        second.z,
        Some(Scale::Continuous { limits: None, .. })
    ));
    assert!(matches!(
        second.fill,
        Some(ColorScale::Continuous { limits: None, .. })
    ));
    assert_eq!(
        second.notes[1],
        "axes and colour rescaled per frame: a change between frames may be a change of scale"
    );
    // A declared limit is global, and kept: only the undeclared domains take the union.
    let mut f = frames();
    f.z = Some(Scale::Continuous {
        label: "height".into(),
        unit: None,
        transform: Transform::Linear,
        limits: Some([-1.0, 20.0]),
        breaks: None,
        reverse: false,
        numbers: None,
    });
    let first = f.select_frame("k1").unwrap();
    assert!(matches!(
        first.z,
        Some(Scale::Continuous {
            limits: Some([-1.0, 20.0]),
            ..
        })
    ));
}

#[test]
fn an_ambiguous_mismatched_or_undeclared_frame_is_refused_by_field() {
    let refused = |edit: &dyn Fn(&mut Figure)| {
        let mut f = frames();
        edit(&mut f);
        messages(&f)
    };
    assert_eq!(
        refused(&|f| axis(f).frames[1].id = "k1".into()),
        [
            "frame.frames[1].id: the frame id `k1` is declared twice",
            "layers[0].mapping.frame: row 6 names the frame `k2`, which the axis does not declare",
        ]
    );
    assert_eq!(
        refused(&|f| axis(f).frames[2].value = FrameValue::Number { value: 1.5 }),
        ["frame.frames: the value 1.5 names two frames: a frame is ambiguous"]
    );
    assert_eq!(
        refused(&|f| axis(f).frames[0].value = FrameValue::Level { value: "a".into() }),
        ["frame.frames: the frames' values are all numbers or all levels"]
    );
    assert_eq!(
        refused(&|f| axis(f).frames[0].value = FrameValue::Number { value: f64::NAN }),
        ["frame.frames: NaN is not a finite frame value"]
    );
    assert_eq!(
        refused(&|f| axis(f).poster = Some("k7".into())),
        ["frame.poster: the poster `k7` is not a declared frame"]
    );
    assert_eq!(
        refused(&|f| axis(f).playback.interval_ms = 0),
        ["frame.playback.interval_ms: a frame is shown for at least a millisecond"]
    );
    assert_eq!(
        refused(&|f| axis(f).frames.clear()),
        ["frame.frames: a frame axis declares at least one frame"]
    );
    assert_eq!(
        refused(&|f| f.layers[0].mapping.frame = None),
        ["layers[0].mapping.frame: a surface of a figure with a frame axis maps the frame each row belongs to",
            "layers[0].table: the vertex (0, 0) appears twice",
        ]
    );
    // A frame whose grid is not the first frame's.
    assert_eq!(
        refused(&|f| {
            if let ColumnValues::Number { data } = &mut f.tables[0].columns[0].values {
                for v in data.iter_mut().skip(12) {
                    *v = v.map(|x| x + 0.5);
                }
            }
        }),
        ["layers[0].table: frame `k3` is not on the first frame's grid: every frame has the same positions"]
    );
    // A frame whose rows are not a grid at all.
    assert_eq!(
        refused(&|f| {
            if let ColumnValues::Text { data } = &mut f.tables[0].columns[3].values {
                data[6] = Some("k1".into());
            }
        }),
        [
            "layers[0].table: frame `k1`: the vertex (0, 0) appears twice",
            "layers[0].table: frame `k2`: 5 vertices on 3 x and 2 y: an irregular or scattered table is not a rectilinear grid",
        ]
    );
    let mut capped = frames();
    capped.scene.as_mut().unwrap().max_cells = 1;
    assert_eq!(
        messages(&capped)[0],
        "layers[0].table: frame `k1`: 2 cells where the scene draws at most 1: a surface is refused, never decimated"
    );
    assert_eq!(
        refused(&|f| {
            axis(f).domains.axes = DomainPolicy::PerFrame;
            f.x = Scale::Continuous {
                label: "x".into(),
                unit: None,
                transform: Transform::Linear,
                limits: Some([0.0, 2.0]),
                breaks: None,
                reverse: false,
                numbers: None,
            };
        }),
        ["frame.domains.axes: a scale's declared limits hold in every frame: `per_frame` axes would not rescale it"]
    );
    assert_eq!(
        refused(&|f| {
            axis(f).domains.color = DomainPolicy::PerFrame;
            f.fill = Some(ColorScale::Continuous {
                label: "height".into(),
                unit: None,
                palette: PaletteKind::Sequential,
                limits: Some([0.0, 9.0]),
                midpoint: None,
                transform: Transform::Linear,
                breaks: None,
                steps: None,
                out_of_range: None,
                numbers: None,
            });
        }),
        ["frame.domains.color: the colour scale's declared limits hold in every frame: a `per_frame` colour would not rescale it"]
    );
    // A frame axis without a scene, and a frame column without an axis.
    let mut f = frames();
    f.scene = None;
    assert!(messages(&f)
        .contains(&"frame: a frame axis steps a scene; the figure has no scene".to_string()));
    let mut f = frames();
    f.frame = None;
    assert!(messages(&f).contains(
        &"layers[0].mapping.frame: a frame column names frames of the figure's frame axis; it has none"
            .to_string()
    ));
}

#[test]
fn the_top_down_view_of_a_frame_axis_is_its_poster_frame() {
    let mut f = frames();
    axis(&mut f).poster = Some("k3".into());
    let top = f.top_down().unwrap();
    assert_eq!(top.problems(&[]), Vec::new());
    assert!(top.frame.is_none() && top.scene.is_none());
    assert_eq!(numbers(&top, "z")[5], Some(9.0));
    assert!(top
        .notes
        .iter()
        .any(|n| n == "clearance = 4.5 L/h (3 of 3)"));
}
